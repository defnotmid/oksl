// Renders every shader in testdata/ (.sksl, .glsl Shadertoy code and .frag
// GLSL fragment shaders, by oksl.SOURCE_EXTENSIONS) and runs the testdata
// compute shaders with oplat's gpu/ package (Vulkan 1.3 or Metal 3)
// against oksl's CPU VM, and compares the results.
//
// Pinned against oplat tag v0.1.24 (commit ad76c7e):
//     odin run tools/gpu_parity -collection:oplat=/path/to/oplat-v0.1.24 -- [out_dir] [testdata_dir]
package gpu_parity

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import oksl "../.."
import parity "../parity"
import gpu "oplat:gpu"

W :: parity.W
H :: parity.H
TEX :: parity.TEX
LAYERS :: parity.LAYERS
LEVELS :: parity.LEVELS
IS_METAL :: ODIN_OS == .Darwin

// Pinned oplat v0.1.24 dependency documented in output & header.
OPLAT_TAG :: "v0.1.24"

// Private pulled-vertex layer shader: corners from gl_VertexID, no push block
// so every fragment shader owns the push block layout without conflict, mapping
// normalized uv (0..1, y down) into gpu/'s +Y-up clip space.
LAYER_VS_OPLAT :: `#version 310 es
layout(location = 0) out vec2 uv;
void main() {
    vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(1.0, 0.0)
    );
    uv = corners[gl_VertexID];
    gl_Position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}`

MAX_CPU_TEXS :: 128

Gpu :: struct {
	dev:            gpu.Device,
	rec:            gpu.Recorder,
	layer_vs:       gpu.Shader,
	target_rgba8:   gpu.Texture,
	target_r32f:    gpu.Texture,
	target_msaa:    gpu.Texture,
	target_resolve: gpu.Texture,
	tex:            [LAYERS]gpu.Texture,
	layers:         gpu.Texture,
	wide:           gpu.Texture,
	bound_r32f:     gpu.Texture,
	bound_rgba16f:  gpu.Texture,
	smp_lin_rep:    gpu.Sampler,
	smp_near_clamp: gpu.Sampler,
	smp_lin_clamp:  gpu.Sampler,
	words_slab:     gpu.Slab,
	words_ptr:      gpu.Gpu_Ptr,
	up_slab:        gpu.Slab,
	up_cpu:         []u8,
	up_ptr:         gpu.Gpu_Ptr,
	down_slab:      gpu.Slab,
	down_cpu:       []u8,
	down_ptr:       gpu.Gpu_Ptr,
	cpu_texs:       [MAX_CPU_TEXS]oksl.Channel_Image,
	bound_rgba16:   []u16,
	limits:         Sampling_Limits,
}

Sampling_Limits :: struct {
	sub_texel_bits: u32,
	mipmap_bits:    u32,
}

// Vulkan 1.3 spec-derived sampling error bound against oksl's CPU sampler:
//  - VkPhysicalDeviceLimits.subTexelPrecisionBits / mipmapPrecisionBits
//    (Vulkan 1.3 §47.1, Table "Required Limits": minimum 4 bits): sub-texel
//    weights and mipmap LOD fractions (Vulkan 1.3 §16.8.2 "Texel Linear
//    Filtering", §16.6 "Level-of-Detail Operation") snap to 2^b divisions
//    without mandating rounding vs truncation or f64 coordinate scaling.
//    Against oksl's 2^-8 round-to-nearest-even grid (within 2^-9 of exact),
//    a conforming snap differs by at most 2^-b when b <= 8, or 2^-9 + 2^-b.
//  - Fixed-point UNORM decoding (Vulkan 1.3 §3.9.1 "Conversion from
//    Normalized Fixed-Point to Floating-Point": c / (2^b - 1), plus SPIR-V
//    Appendix A division precision <= 2.5 ULP for unfiltered reads) and
//    filtering / binary16 / binary32 representation (Vulkan 1.3 §3.10.2,
//    §16.8: half an LSB for filtered UNORM, 0.5 ULP for f16 at max_mag).
//  - On Metal (IS_METAL), Metal 3 exposes no precision-bit limits; we keep
//    the measured Apple Silicon tolerances paired with parity.metal_lod.
snap_weight_err :: proc(bits: u32) -> f32 {
	b := clamp(bits, 4, 24)
	step := math.ldexp(f32(1), -int(b))
	return step if b <= 8 else f32(1.0 / 512.0) + step
}

f16_ulp :: proc(mag: f32) -> f32 {
	if !(mag > 0) {
		return 0
	}
	return math.ldexp(f32(1), int(math.floor(math.log2(mag))) - 10)
}

f32_ulp :: proc(mag: f32) -> f32 {
	if !(mag > 0) {
		return 0
	}
	return math.ldexp(f32(1), int(math.floor(math.log2(mag))) - 23)
}

format_filter_err :: proc(format: oksl.Channel_Format, filtered: bool, max_mag: f32) -> f32 {
	if !filtered {
		#partial switch format {
		case .Rgba8, .Gray8, .Gray16:
			return 3e-7
		case .Rgba16f, .F32:
			return 0
		}
		return 0
	}
	#partial switch format {
	case .Rgba8, .Gray8:
		return 0.5 / 255.0
	case .Gray16:
		return 0.5 / 65535.0
	case .Rgba16f:
		return 0.5 * f16_ulp(max_mag)
	case .F32:
		return 4 * f32_ulp(max_mag)
	}
	return 0
}

sampling_tolerance :: proc(lim: Sampling_Limits, format: oksl.Channel_Format, filter: oksl.Channel_Filter, has_mips: bool, span, max_mag: f32) -> f32 {
	if IS_METAL {
		#partial switch format {
		case .Rgba8, .Gray8:
			return 4.1e-3 if filter == .Linear else 1.3e-4
		case .Gray16:
			return 4.1e-3 if filter == .Linear else 8e-6
		case .Rgba16f:
			return 0.033 if filter == .Linear else 1e-3
		case .F32:
			return 1e-6
		}
		return 1e-6
	}
	e_s := snap_weight_err(lim.sub_texel_bits) if filter == .Linear else 0
	e_m := snap_weight_err(lim.mipmap_bits) if has_mips else 0
	return span * (2 * e_s + e_m) + format_filter_err(format, filter == .Linear || has_mips, max_mag)
}

UP_SLAB_SIZE :: 4 << 20
DOWN_SLAB_SIZE :: 4 << 20

main :: proc() {
	args := os.args[1:]
	out_dir := args[0] if len(args) > 0 else "parity_out"
	data_dir := args[1] if len(args) > 1 else "testdata"
	os.make_directory_all(out_dir)
	parity.make_data()

	g: Gpu
	if !gpu_init(&g) {
		fmt.eprintln("gpu_parity: failed to initialize oplat:gpu device")
		os.exit(2)
	}
	defer gpu_destroy(&g)
	if IS_METAL {
		fmt.printfln("oplat:gpu (%s): %s (software=%v)", OPLAT_TAG, g.dev.name, g.dev.software)
	} else {
		fmt.printfln("oplat:gpu (%s): %s (software=%v, subTexel=%d, mipmap=%d)", OPLAT_TAG, g.dev.name, g.dev.software, g.limits.sub_texel_bits, g.limits.mipmap_bits)
	}

	infos, _ := os.read_all_directory_by_path(data_dir, context.allocator)
	names := make([dynamic]string)
	for fi in infos {
		if o, known := oksl.options_of_path(fi.name); known && o.stage == .Fragment {
			append(&names, fi.fullpath)
		}
	}
	slice.sort(names[:])

	failed := 0
	checks := 0
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	for path in names {
		name := filepath.base(path)
		checks += 1
		if name == "bound_channels.frag" {
			detail, ok := bound_channels_oplat_check(&g, out_dir, &scratch)
			if !ok {
				failed += 1
			}
			fmt.printfln("%-20s %s  %s", name, detail, "ok" if ok else "MISMATCH")
			free_all(context.temp_allocator)
			continue
		}
		src, _ := os.read_entire_file(path, context.allocator)
		options, _ := oksl.options_of_path(path)
		m, errors, ok := oksl.compile(string(src), options)
		delete(src)
		if !ok {
			fmt.printfln("%-20s compile error:\n%s", name, oksl.format_errors(errors, context.temp_allocator))
			failed += 1
			free_all(context.temp_allocator)
			continue
		}
		rec_bytes := build_fixed_uniforms(m)
		rec_ptr := g.words_ptr
		span_buf: [1]oksl.Gpu_Span
		spans: []oksl.Gpu_Span
		if len(rec_bytes) > 0 {
			padded := (len(rec_bytes) + 3) &~ 3
			copy(g.up_cpu[:len(rec_bytes)], rec_bytes)
			if padded > len(rec_bytes) {
				slice.zero(g.up_cpu[len(rec_bytes):padded])
			}
			rec_ptr = g.up_ptr
			span_buf[0] = {base = u64(rec_ptr), bytes = g.up_cpu[:padded]}
			spans = span_buf[:]
		} else if name == "pointee_handles.frag" {
			words := slice.reinterpret([]u32, g.up_cpu[:32])
			words[0] = u32(g.tex[0])
			words[1] = u32(g.smp_lin_rep)
			words[2] = 0
			words[3] = 0
			tint := [4]f32{1, 0.8, 0.6, 1}
			copy(g.up_cpu[16:32], slice.bytes_from_ptr(&tint, 16))
			rec_ptr = g.up_ptr
			span_buf[0] = {base = u64(rec_ptr), bytes = g.up_cpu[:32]}
			spans = span_buf[:]
		} else {
			for f in m.push.fields {
				if f.kind == .Pointer {
					span_buf[0] = {base = u64(g.words_ptr), bytes = slice.to_bytes(parity.test_words[:])}
					spans = span_buf[:]
					break
				}
			}
		}
		push := build_frag_push(&g, m, rec_ptr)
		gpu_px, gpu_ok := render_fixed_fragment(&g, m, push)
		if !gpu_ok {
			fmt.printfln("%-20s GPU render failed", name)
			failed += 1
			delete(rec_bytes)
			delete(push)
			oksl.destroy(m)
			free_all(context.temp_allocator)
			continue
		}
		cpu_px := cpu_fragment_rgba8(m, push, spans, g.cpu_texs[:], &scratch)
		if !parity.compare_rgba8(name, "gpu", out_dir, cpu_px, gpu_px) {
			failed += 1
		}
		delete(rec_bytes)
		delete(push)
		delete(gpu_px)
		oksl.destroy(m)
		free_all(context.temp_allocator)
	}

	report_max :: proc(name: string, d: int, ok: bool, failed, checks: ^int) {
		checks^ += 1
		good := ok && d <= 2
		if !good {
			failed^ += 1
		}
		fmt.printfln("%-20s max diff %d  %s", name, d, "ok" if good else "MISMATCH")
	}
	id_d, id_ok := vertex_id_check(&g)
	report_max("gl_VertexID", id_d, id_ok, &failed, &checks)
	idx_d, idx_ok := vertex_id_indexed_check(&g)
	report_max("gl_VertexID idx", idx_d, idx_ok, &failed, &checks)
	iid_d, iid_ok := instance_id_check(&g)
	report_max("gl_InstanceID", iid_d, iid_ok, &failed, &checks)
	mask_d, mask_ok := sample_mask_check(&g)
	report_max("gl_SampleMask", mask_d, mask_ok, &failed, &checks)

	checks += facing_checks(&g, &failed)
	checks += run_compute_checks(&g, data_dir, &failed)
	checks += bound_formats_check(&g, &scratch, &failed)
	checks += bound_layers_check(&g, &scratch, &failed)

	if g.dev.validation_errors > 0 {
		fmt.eprintfln("gpu_parity: %d validation errors reported!", g.dev.validation_errors)
		failed += 1
	}

	fmt.printfln("%d/%d shaders match (images in %s, validation_errors=%d)", checks - failed, checks, out_dir, g.dev.validation_errors)
	if failed > 0 {
		os.exit(1)
	}
}

make_gpu_shader :: proc(m: ^oksl.Module) -> gpu.Shader {
	return gpu.Shader{
		spirv       = slice.to_bytes(m.spirv),
		spirv_entry = oksl.SPIRV_ENTRY,
		msl         = m.msl,
		msl_entry   = oksl.MSL_ENTRY,
	}
}

register_cpu_tex :: proc(g: ^Gpu, tex: gpu.Texture, im: oksl.Channel_Image) {
	slot := int(u32(tex) & 0xFFFF)
	assert(slot > 0 && slot < len(g.cpu_texs))
	g.cpu_texs[slot] = im
}

upload_texture_levels :: proc(g: ^Gpu, tex: gpu.Texture, fmt_size: int, w0, h0, levels, layers: int, get_level: proc(ctx: rawptr, l, layer: int) -> []u8, ctx: rawptr) {
	off := 0
	for layer in 0 ..< layers {
		for l in 0 ..< levels {
			off = (off + fmt_size - 1) &~ (fmt_size - 1)
			bytes := get_level(ctx, l, layer)
			assert(off + len(bytes) <= UP_SLAB_SIZE)
			copy(g.up_cpu[off:], bytes)
			off += len(bytes)
		}
	}
	gpu.begin(&g.rec)
	gpu.texture_init(&g.rec, tex)
	off = 0
	for layer in 0 ..< layers {
		for l in 0 ..< levels {
			off = (off + fmt_size - 1) &~ (fmt_size - 1)
			lw, lh := u32(max(w0 >> uint(l), 1)), u32(max(h0 >> uint(l), 1))
			gpu.copy_buffer_to_texture(&g.rec, gpu.Gpu_Ptr(u64(g.up_ptr) + u64(off)), tex, {level = u32(l), layer = u32(layer), width = lw, height = lh})
			off += int(lw) * int(lh) * fmt_size
		}
	}
	gpu.barrier(&g.rec, {.Copy}, {.Vertex, .Fragment, .Compute})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
}

gpu_init :: proc(g: ^Gpu) -> bool {
	library := os.get_env("OPLAT_VULKAN_LIBRARY", context.temp_allocator)
	if err := gpu.device_init(&g.dev, {debug = true, vulkan_library = library}); err != .None {
		fmt.eprintfln("gpu.device_init: %v (%s)", err, g.dev.missing)
		return false
	}
	g.limits = query_sampling_limits(&g.dev)
	if err := gpu.recorder_init(&g.dev, &g.rec); err != .None {
		fmt.eprintfln("gpu.recorder_init: %v", err)
		return false
	}

	vm, verrs, vok := oksl.compile(LAYER_VS_OPLAT, {profile = .Glsl, stage = .Vertex})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	g.layer_vs = gpu.Shader{
		spirv       = slice.clone(slice.to_bytes(vm.spirv)),
		spirv_entry = oksl.SPIRV_ENTRY,
		msl         = strings.clone(vm.msl),
		msl_entry   = oksl.MSL_ENTRY,
	}

	ok_t :: proc(t: gpu.Texture, err: gpu.Error, name: string) -> bool {
		if err != .None {
			fmt.eprintfln("texture_create %s failed: %v (%s)", name, err, "")
			return false
		}
		return t != 0
	}
	err: gpu.Error
	g.target_rgba8, err = gpu.texture_create(&g.dev, {width = W, height = H, format = .RGBA8_Unorm, usage = {.Color_Target}})
	if !ok_t(g.target_rgba8, err, "target_rgba8") {return false}
	g.target_r32f, err = gpu.texture_create(&g.dev, {width = W, height = H, format = .R32_Float, usage = {.Color_Target}})
	if !ok_t(g.target_r32f, err, "target_r32f") {return false}
	g.target_msaa, err = gpu.texture_create(&g.dev, {width = W, height = H, format = .RGBA8_Unorm, usage = {.Color_Target}, samples = 4})
	if !ok_t(g.target_msaa, err, "target_msaa") {return false}
	g.target_resolve, err = gpu.texture_create(&g.dev, {width = W, height = H, format = .RGBA8_Unorm, usage = {.Color_Target}})
	if !ok_t(g.target_resolve, err, "target_resolve") {return false}
	gpu.begin(&g.rec)
	gpu.texture_init(&g.rec, g.target_rgba8)
	gpu.texture_init(&g.rec, g.target_r32f)
	gpu.texture_init(&g.rec, g.target_msaa)
	gpu.texture_init(&g.rec, g.target_resolve)
	gpu.wait(&g.dev, gpu.submit(&g.rec))

	for &t in g.tex {
		t, err = gpu.texture_create(&g.dev, {width = TEX, height = TEX, format = .RGBA8_Unorm, usage = {.Sampled}, levels = LEVELS})
		if !ok_t(t, err, "tex") {return false}
	}
	g.layers, err = gpu.texture_create(&g.dev, {width = TEX, height = TEX, format = .RGBA8_Unorm, usage = {.Sampled}, levels = LEVELS, layers = LAYERS})
	if !ok_t(g.layers, err, "layers") {return false}
	g.wide, err = gpu.texture_create(&g.dev, {width = parity.WIDE_W, height = parity.WIDE_H, format = .RGBA8_Unorm, usage = {.Sampled}, levels = parity.WIDE_LEVELS})
	if !ok_t(g.wide, err, "wide") {return false}
	g.bound_r32f, err = gpu.texture_create(&g.dev, {width = parity.BOUND_R_W, height = parity.BOUND_R_H, format = .R32_Float, usage = {.Sampled}})
	if !ok_t(g.bound_r32f, err, "bound_r32f") {return false}
	g.bound_rgba16f, err = gpu.texture_create(&g.dev, {width = parity.BOUND_RGBA_W, height = parity.BOUND_RGBA_H, format = .RGBA16_Float, usage = {.Sampled}})
	if !ok_t(g.bound_rgba16f, err, "bound_rgba16f") {return false}

	g.smp_lin_rep = gpu.sampler({filter = .Linear, address_u = .Repeat, address_v = .Repeat})
	g.smp_near_clamp = gpu.sampler({filter = .Nearest, address_u = .Clamp, address_v = .Clamp})
	g.smp_lin_clamp = gpu.sampler({filter = .Linear, address_u = .Clamp, address_v = .Clamp})

	if g.words_slab, err = gpu.slab_create(&g.dev, .Cpu_Write, size_of(parity.test_words)); err != .None {return false}
	g.words_ptr = gpu.slab_gpu(&g.dev, g.words_slab)
	w_cpu := gpu.slab_cpu(&g.dev, g.words_slab)
	mem.copy(raw_data(w_cpu), &parity.test_words, size_of(parity.test_words))

	if g.up_slab, err = gpu.slab_create(&g.dev, .Cpu_Write, UP_SLAB_SIZE); err != .None {return false}
	g.up_ptr = gpu.slab_gpu(&g.dev, g.up_slab)
	g.up_cpu = gpu.slab_cpu(&g.dev, g.up_slab)

	if g.down_slab, err = gpu.slab_create(&g.dev, .Cpu_Read, DOWN_SLAB_SIZE); err != .None {return false}
	g.down_ptr = gpu.slab_gpu(&g.dev, g.down_slab)
	g.down_cpu = gpu.slab_cpu(&g.dev, g.down_slab)

	// Upload checker 2D textures & register CPU images.
	layer_lvl_bytes: [LAYERS][LEVELS][]u8
	for layer in 0 ..< LAYERS {
		for l in 0 ..< LEVELS {
			n := TEX >> uint(l)
			nb := n * n * 4
			buf := make([]u8, nb)
			off := parity.level_offset(l)
			for i in 0 ..< nb {
				buf[i] = parity.layer_pixel(off + i, layer)
			}
			layer_lvl_bytes[layer][l] = buf
		}
		Layer_Ctx :: struct { lvls: ^[LEVELS][]u8 }
		lctx := Layer_Ctx{&layer_lvl_bytes[layer]}
		upload_texture_levels(g, g.tex[layer], 4, TEX, TEX, LEVELS, 1, proc(p: rawptr, l, _: int) -> []u8 {
			return (^Layer_Ctx)(p).lvls[l]
		}, &lctx)
		cpu_lvls := make([]oksl.Channel_Level, LEVELS - 1)
		for l in 1 ..< LEVELS {
			n := TEX >> uint(l)
			cpu_lvls[l - 1] = {texels = layer_lvl_bytes[layer][l], width = n, height = n}
		}
		register_cpu_tex(g, g.tex[layer], {format = .Rgba8, pixels = layer_lvl_bytes[layer][0], width = TEX, height = TEX, levels = cpu_lvls})
	}

	// Upload checker array layers.
	Layers_Ctx :: struct { all: ^[LAYERS][LEVELS][]u8 }
	lall := Layers_Ctx{&layer_lvl_bytes}
	upload_texture_levels(g, g.layers, 4, TEX, TEX, LEVELS, LAYERS, proc(p: rawptr, l, layer: int) -> []u8 {
		return (^Layers_Ctx)(p).all[layer][l]
	}, &lall)
	arr_lvls := make([]oksl.Channel_Level, LEVELS - 1)
	arr_l0 := make([]u8, LAYERS * TEX * TEX * 4)
	for layer in 0 ..< LAYERS {
		copy(arr_l0[layer * TEX * TEX * 4:], layer_lvl_bytes[layer][0])
	}
	for l in 1 ..< LEVELS {
		n := TEX >> uint(l)
		nb := n * n * 4
		packed := make([]u8, LAYERS * nb)
		for layer in 0 ..< LAYERS {
			copy(packed[layer * nb:], layer_lvl_bytes[layer][l])
		}
		arr_lvls[l - 1] = {texels = packed, width = n, height = n}
	}
	register_cpu_tex(g, g.layers, {format = .Rgba8, pixels = arr_l0, width = TEX, height = TEX, layers = LAYERS, levels = arr_lvls})

	// Upload wide texture.
	upload_texture_levels(g, g.wide, 4, parity.WIDE_W, parity.WIDE_H, parity.WIDE_LEVELS, 1, proc(_: rawptr, l, _: int) -> []u8 {
		w, h, o := parity.wide_size(l)
		return parity.wide_pixels[o:][:w * h * 4]
	}, nil)
	wide_lvls := make([]oksl.Channel_Level, parity.WIDE_LEVELS - 1)
	for l in 1 ..< parity.WIDE_LEVELS {
		w, h, o := parity.wide_size(l)
		wide_lvls[l - 1] = {texels = parity.wide_pixels[o:][:w * h * 4], width = w, height = h}
	}
	wide_w0, wide_h0, _ := parity.wide_size(0)
	register_cpu_tex(g, g.wide, {format = .Rgba8, pixels = parity.wide_pixels[:wide_w0 * wide_h0 * 4], width = parity.WIDE_W, height = parity.WIDE_H, levels = wide_lvls})

	// Upload bound_r32f and bound_rgba16f for bound_channels.
	upload_texture_levels(g, g.bound_r32f, 4, parity.BOUND_R_W, parity.BOUND_R_H, 1, 1, proc(_: rawptr, _, _: int) -> []u8 {
		return slice.to_bytes(parity.bound_r_texels[:])
	}, nil)
	register_cpu_tex(g, g.bound_r32f, oksl.channel_image(parity.bound_r_texels[:], parity.BOUND_R_W, parity.BOUND_R_H))

	g.bound_rgba16 = make([]u16, parity.BOUND_RGBA_W * parity.BOUND_RGBA_H * 4)
	for v, i in parity.bound_rgba_texels {
		for k in 0 ..< 4 {
			g.bound_rgba16[i * 4 + k] = transmute(u16)f16(v[k])
		}
	}
	R16_Ctx :: struct { b: []u8 }
	r16ctx := R16_Ctx{slice.to_bytes(g.bound_rgba16)}
	upload_texture_levels(g, g.bound_rgba16f, 8, parity.BOUND_RGBA_W, parity.BOUND_RGBA_H, 1, 1, proc(p: rawptr, _, _: int) -> []u8 {
		return (^R16_Ctx)(p).b
	}, &r16ctx)
	register_cpu_tex(g, g.bound_rgba16f, {format = .Rgba16f, pixels = slice.to_bytes(g.bound_rgba16), width = parity.BOUND_RGBA_W, height = parity.BOUND_RGBA_H})

	return true
}

gpu_destroy :: proc(g: ^Gpu) {
	delete(g.layer_vs.spirv)
	delete(g.layer_vs.msl)
	delete(g.bound_rgba16)
	gpu.slab_destroy(&g.dev, g.down_slab)
	gpu.slab_destroy(&g.dev, g.up_slab)
	gpu.slab_destroy(&g.dev, g.words_slab)
	gpu.texture_destroy(&g.dev, g.bound_rgba16f)
	gpu.texture_destroy(&g.dev, g.bound_r32f)
	gpu.texture_destroy(&g.dev, g.wide)
	gpu.texture_destroy(&g.dev, g.layers)
	for t in g.tex {gpu.texture_destroy(&g.dev, t)}
	gpu.texture_destroy(&g.dev, g.target_resolve)
	gpu.texture_destroy(&g.dev, g.target_msaa)
	gpu.texture_destroy(&g.dev, g.target_r32f)
	gpu.texture_destroy(&g.dev, g.target_rgba8)
	gpu.recorder_destroy(&g.rec)
	gpu.device_destroy(&g.dev)
}

build_fixed_uniforms :: proc(m: ^oksl.Module) -> []u8 {
	if len(m.uniforms) == 0 || m.block_size == 0 {
		return nil
	}
	block := make([]u8, m.block_size)
	ch := [3]f32{TEX, TEX, 1}
	oksl.write_builtins(m, block, {
		resolution         = {W, H, 1},
		time               = parity.TIME,
		time_delta         = 1.0 / 60,
		frame              = 90,
		frame_rate         = 60,
		channel_resolution = {ch, ch, ch, {parity.WIDE_W, parity.WIDE_H, 1}},
	})
	oksl.set_uniform(m, block, "uSpeed", {0.5})
	oksl.set_uniform(m, block, "uScale", {1.5})
	oksl.set_uniform(m, block, "uTint", {1, 0.9, 0.8})
	oksl.set_uniform(m, block, "uPalette", {1, 0.2, 0.2, 1}, 0)
	oksl.set_uniform(m, block, "uPalette", {0.2, 1, 0.2, 1}, 1)
	oksl.set_uniform(m, block, "uPalette", {0.2, 0.2, 1, 1}, 2)
	oksl.set_uniform(m, block, "uRot", {0.8, 0.6, -0.6, 0.8})
	oksl.set_uniform(m, block, "uMode", {1})
	oksl.set_uniform(m, block, "uInvert", {0})
	return block
}

write_frag_push_val :: proc(push: []u8, name: string, offset, size: int) {
	dst := push[offset:offset + size]
	switch name {
	case "iResolution":
		v := [3]f32{W, H, 1}
		copy(dst, slice.bytes_from_ptr(&v, 12))
	case "iTime":
		v := f32(parity.TIME)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uScale":
		v := f32(1.5)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uTint":
		v := [3]f32{1, 0.9, 0.8}
		copy(dst, slice.bytes_from_ptr(&v, 12))
	case "uPalette":
		v := [3][4]f32{{1, 0.2, 0.2, 1}, {0.2, 1, 0.2, 1}, {0.2, 0.2, 1, 1}}
		copy(dst, slice.bytes_from_ptr(&v, 48))
	case "uRot":
		v := [4]f32{0.8, 0.6, -0.6, 0.8}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "uMode":
		v := i32(1)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uInvert":
		v := u32(0)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	}
}

build_frag_push :: proc(g: ^Gpu, m: ^oksl.Module, ptr_val: gpu.Gpu_Ptr) -> []u8 {
	if m.push.size == 0 {
		return nil
	}
	push := make([]u8, (m.push.size + 3) &~ 3)
	ch_idx := 0
	for f in m.push.fields {
		switch f.kind {
		case .Pointer:
			v := u64(ptr_val)
			copy(push[f.offset:f.offset + 8], slice.bytes_from_ptr(&v, 8))
		case .Texture:
			tex: gpu.Texture
			switch {
			case ch_idx in m.channel_arrays:
				tex = g.layers
			case parity.channel_wide(m.channel_arrays, ch_idx):
				tex = g.wide
			case:
				tex = g.tex[ch_idx % LAYERS]
			}
			v := u32(tex)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&v, 4))
			ch_idx += 1
		case .Sampler:
			v := u32(g.smp_lin_rep)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&v, 4))
		case .Value:
			write_frag_push_val(push, f.name, f.offset, f.size)
		case .Image:
		}
	}
	return push
}

render_rgba8_with_pipe :: proc(g: ^Gpu, pipe: gpu.Graphics_Pipeline, push: []u8) -> []u8 {
	gpu.begin(&g.rec)
	pass := gpu.Pass{}
	pass.colors[0] = {texture = g.target_rgba8, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}
	gpu.pass_begin(&g.rec, pass)
	gpu.draw_bytes(&g.rec, pipe, push, 6, 1, 0, 0)
	gpu.pass_end(&g.rec)
	gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_buffer(&g.rec, g.target_rgba8, g.down_ptr)
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	px := make([]u8, W * H * 4)
	copy(px, g.down_cpu[:W * H * 4])
	return px
}

render_fixed_fragment :: proc(g: ^Gpu, m: ^oksl.Module, push: []u8) -> ([]u8, bool) {
	pipe, err := gpu.pipeline_create(&g.dev, {
		vertex   = g.layer_vs,
		fragment = make_gpu_shader(m),
		colors   = {0 = {format = .RGBA8_Unorm}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if err != .None {
		fmt.eprintfln("pipeline_create failed: %v", err)
		return nil, false
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)
	return render_rgba8_with_pipe(g, pipe, push), true
}

cpu_fragment_rgba8 :: proc(m: ^oksl.Module, push: []u8, spans: []oksl.Gpu_Span, textures: []oksl.Channel_Image, scratch: ^oksl.Scratch) -> []u8 {
	cpu_px := make([]u8, W * H * 4, context.temp_allocator)
	for i in 0 ..< W * H {
		cpu_px[i * 4 + 3] = 255
	}
	oksl.run(&m.program, push, W, H, cpu_px, W * 4, scratch, {
		spans    = spans,
		textures = textures,
		samplers = oksl.OPLAT_SAMPLERS[:],
	})
	return cpu_px
}

render_f32_4pass :: proc(g: ^Gpu, pipe: gpu.Graphics_Pipeline, push: []u8, comp_offset: int, vcount := u32(6), clear := [4]f32{0, 0, 0, 1}) -> [][4]f32 {
	plane_bytes :: W * H * 4
	gpu.begin(&g.rec)
	for comp in 0 ..< 4 {
		c := u32(comp)
		copy(push[comp_offset:comp_offset + 4], slice.bytes_from_ptr(&c, 4))
		pass := gpu.Pass{}
		pass.colors[0] = {texture = g.target_r32f, load = .Clear, store = .Store, clear = {clear[comp], 0, 0, 1}}
		gpu.pass_begin(&g.rec, pass)
		gpu.draw_bytes(&g.rec, pipe, push, vcount, 1, 0, 0)
		gpu.pass_end(&g.rec)
		gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
		gpu.copy_texture_to_buffer(&g.rec, g.target_r32f, gpu.Gpu_Ptr(u64(g.down_ptr) + u64(comp * plane_bytes)))
		if comp < 3 {
			gpu.barrier(&g.rec, {.Copy}, {.Color_Output})
		}
	}
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	out := make([][4]f32, W * H, context.temp_allocator)
	for comp in 0 ..< 4 {
		plane := slice.reinterpret([]f32, g.down_cpu[comp * plane_bytes:][:plane_bytes])
		for i in 0 ..< W * H {
			out[i][comp] = plane[i]
		}
	}
	return out
}

// ---- Fragment shader special checks ------------------------------------------------------

// Port of bound_channels to gpu/'s supported float formats (R32_Float Nearest + RGBA16_Float Nearest/Linear) via 4-pass R32_Float.
bound_channels_oplat_check :: proc(g: ^Gpu, out_dir: string, scratch: ^oksl.Scratch) -> (string, bool) {
	src := `#version 310 es
precision highp float;
push BC {
	texture2D tR;
	texture2D tRgba16;
	sampler smpNear;
	sampler smpLin;
	uint comp;
} b;
layout(location = 0) in vec2 uv;
layout(location = 0) out float out_c;
void main() {
	ivec2 px = ivec2(gl_FragCoord.xy);
	ivec2 szR = max(textureSize(b.tR, 0), ivec2(1));
	ivec2 szRgba = max(textureSize(b.tRgba16, 0), ivec2(1));
	ivec2 pR = ivec2(px.x % szR.x, px.y % szR.y);
	ivec2 pRgba = ivec2(px.x % szRgba.x, px.y % szRgba.y);
	vec2 cR = (vec2(pR) + 0.5) / vec2(szR);
	vec2 cRgba = (vec2(pRgba) + 0.5) / vec2(szRgba);

	float edgeU = (px.x & 2) == 0 ? -0.75 : 1.75;
	float edgeV = (px.y & 2) == 0 ? -0.5 : 1.5;
	vec2 clampUv = (px.x & 4) == 0 ? vec2(edgeU, cRgba.y) : vec2(cRgba.x, edgeV);

	vec4 n0 = textureLod(b.tR, b.smpNear, cR, 0.0);
	vec4 n1 = textureLod(b.tRgba16, b.smpNear, cRgba, 0.0);
	vec4 n2 = texture(b.tRgba16, b.smpNear, clampUv);
	vec4 n3 = texelFetch(b.tR, pR, 0);
	vec4 n4 = texelFetch(b.tRgba16, pRgba, 0);
	vec4 n5 = vec4(vec2(szR), vec2(szRgba));

	vec2 localUv = vec2(fract(uv.x * 4.0), (uv.y - 0.5) * 2.0);
	vec2 linUv = localUv * 1.5 - 0.25;
	vec4 l0 = textureLod(b.tRgba16, b.smpLin, linUv, 0.0);
	vec4 l1 = textureGrad(b.tRgba16, b.smpLin, linUv, vec2(0.08, 0.0), vec2(0.0, 0.08));

	int band = clamp(px.x / 32, 0, 7);
	vec4 res;
	if (px.y < 72) {
		res = band == 0 ? n0 : band == 1 ? n1 : band == 2 ? n2 : band == 3 ? n3 : band == 4 ? n4 : n5;
	} else {
		res = (band & 1) == 0 ? l0 : l1;
	}
	out_c = res[b.comp];
}`
	m, errs, ok := oksl.compile(src, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(m)
	if !ok {
		return oksl.format_errors(errs, context.temp_allocator), false
	}
	pipe, perr := gpu.pipeline_create(&g.dev, {
		vertex   = g.layer_vs,
		fragment = make_gpu_shader(m),
		colors   = {0 = {format = .R32_Float}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if perr != .None {
		return fmt.tprintf("pipeline failed: %v", perr), false
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	P :: struct { tR, tRgba16, smpNear, smpLin, comp: u32 }
	pv := P{tR = u32(g.bound_r32f), tRgba16 = u32(g.bound_rgba16f), smpNear = u32(g.smp_near_clamp), smpLin = u32(g.smp_lin_clamp)}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))
	gpu_f := render_f32_4pass(g, pipe, pb, int(offset_of(P, comp)))

	cpu_f := make([][4]f32, W * H, context.temp_allocator)
	tmp := make([][4]f32, W * H, context.temp_allocator)
	for comp in 0 ..< 4 {
		pv.comp = u32(comp)
		oksl.run_f32(&m.program, pb, W, H, tmp, scratch, {textures = g.cpu_texs[:], samplers = oksl.OPLAT_SAMPLERS[:]})
		for i in 0 ..< W * H {
			cpu_f[i][comp] = tmp[i][0]
		}
	}

	lin_tol := sampling_tolerance(g.limits, .Rgba16f, .Linear, false, 3.0, 2.0)
	near_err, lin_err: f32
	mismatches := 0
	for y in 0 ..< H {
		for x in 0 ..< W {
			gp, cp := gpu_f[y * W + x], cpu_f[y * W + x]
			for k in 0 ..< 4 {
				d := abs(gp[k] - cp[k])
				if y < 72 {
					near_err = max(near_err, d)
					if gp[k] != cp[k] {
						mismatches += 1
					}
				} else {
					lin_err = max(lin_err, d)
					if !(d <= lin_tol) {
						mismatches += 1
					}
				}
			}
		}
	}
	_ = out_dir
	return fmt.tprintf("nearest err %.6f, linear err %.6f (within %.2g), mismatches %d", near_err, lin_err, lin_tol, mismatches), mismatches == 0
}

// ---- Vertex, MSAA, and facing checks ----------------------------------------------------

OPLAT_VERTEX_ID_VS :: `#version 310 es
struct Corner { vec4 position; vec4 color; };
push P {
	readonly Corner* corners;
	vec4 size;
} p;
layout(location = 0) out vec4 vColor;
void main() {
	Corner c = p.corners[gl_VertexID];
	vColor = c.color;
	gl_Position = vec4(2.0 * c.position.x / p.size.x - 1.0, 1.0 - 2.0 * c.position.y / p.size.y, 0.0, 1.0);
}`

OPLAT_VERTEX_ID_FS :: `#version 310 es
precision highp float;
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 c;
void main() { c = vColor; }`

vertex_id_check :: proc(g: ^Gpu) -> (max_d: int, ok: bool) {
	vm, verrs, vok := oksl.compile(OPLAT_VERTEX_ID_VS, {profile = .Glsl, stage = .Vertex})
	defer oksl.destroy(vm)
	fm, ferrs, fok := oksl.compile(OPLAT_VERTEX_ID_FS, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(fm)
	if !vok || !fok {
		fmt.eprint(oksl.format_errors(verrs), oksl.format_errors(ferrs))
		return 0, false
	}
	pipe, err := gpu.pipeline_create(&g.dev, {
		vertex   = make_gpu_shader(vm),
		fragment = make_gpu_shader(fm),
		colors   = {0 = {format = .RGBA8_Unorm}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if err != .None {return 0, false}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	FIRST :: 2
	corners := parity.vertex_id_corners(FIRST)
	cbytes := slice.to_bytes(corners)
	copy(g.up_cpu[:len(cbytes)], cbytes)

	P :: struct { corners: u64, size: [4]f32 }
	pv := P{corners = u64(g.up_ptr), size = {W, H, 0, 0}}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))

	gpu.begin(&g.rec)
	pass := gpu.Pass{}
	pass.colors[0] = {texture = g.target_rgba8, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}
	gpu.pass_begin(&g.rec, pass)
	gpu.draw_bytes(&g.rec, pipe, pb, 6, 1, FIRST, 0)
	gpu.pass_end(&g.rec)
	gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_buffer(&g.rec, g.target_rgba8, g.down_ptr)
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	gpu_px := g.down_cpu[:W * H * 4]

	return vertex_id_cpu_compare(vm, pb, {{base = u64(g.up_ptr), bytes = cbytes}}, FIRST, gpu_px), true
}

vertex_id_indexed_check :: proc(g: ^Gpu) -> (max_d: int, ok: bool) {
	vm, verrs, vok := oksl.compile(OPLAT_VERTEX_ID_VS, {profile = .Glsl, stage = .Vertex})
	defer oksl.destroy(vm)
	fm, ferrs, fok := oksl.compile(OPLAT_VERTEX_ID_FS, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(fm)
	if !vok || !fok {
		fmt.eprint(oksl.format_errors(verrs), oksl.format_errors(ferrs))
		return 0, false
	}
	pipe, err := gpu.pipeline_create(&g.dev, {
		vertex   = make_gpu_shader(vm),
		fragment = make_gpu_shader(fm),
		colors   = {0 = {format = .RGBA8_Unorm}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if err != .None {return 0, false}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	BASE :: 3
	// Poison at 0..2, 4 quad corners at 3..6, indexed by {0, 1, 2, 0, 2, 3}.
	corners := make([]parity.Corner, BASE + 4, context.temp_allocator)
	for i in 0 ..< BASE {
		corners[i] = {{1e6 * f32(1 - 2 * (i % 2)), 1e6, 0, 0}, {1, 0, 1, 1}}
	}
	quad4 := [4][2]f32{{0, 0}, {0, H}, {W, H}, {W, 0}}
	for q, i in quad4 {
		corners[BASE + i] = {{q.x, q.y, 0, 1}, {q.x / W, q.y / H, 0.25, 1}}
	}
	indices := [6]u32{0, 1, 2, 0, 2, 3}
	cbytes := slice.to_bytes(corners)
	ibytes := slice.to_bytes(indices[:])
	idx_off := (len(cbytes) + 15) &~ 15
	copy(g.up_cpu[:len(cbytes)], cbytes)
	copy(g.up_cpu[idx_off:idx_off + len(ibytes)], ibytes)
	idx_ptr := gpu.Gpu_Ptr(u64(g.up_ptr) + u64(idx_off))

	P :: struct { corners: u64, size: [4]f32 }
	pv := P{corners = u64(g.up_ptr), size = {W, H, 0, 0}}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))

	gpu.begin(&g.rec)
	pass := gpu.Pass{}
	pass.colors[0] = {texture = g.target_rgba8, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}
	gpu.pass_begin(&g.rec, pass)
	gpu.draw_indexed_bytes(&g.rec, pipe, pb, idx_ptr, .U32, 6, 1, BASE, 0)
	gpu.pass_end(&g.rec)
	gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_buffer(&g.rec, g.target_rgba8, g.down_ptr)
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	gpu_px := g.down_cpu[:W * H * 4]

	// Build shifted corners in CPU order (vertex 0..5 = BASE + indices[0..5]) to verify exact raster match.
	exp_corners := make([]parity.Corner, 6, context.temp_allocator)
	for i in 0 ..< 6 {
		exp_corners[i] = corners[BASE + int(indices[i])]
	}
	return vertex_id_cpu_compare(vm, pb, {{base = u64(g.up_ptr), bytes = slice.to_bytes(exp_corners)}}, 0, gpu_px), true
}

vertex_id_cpu_compare :: proc(vm: ^oksl.Module, pb: []u8, spans: []oksl.Gpu_Span, first: int, gpu_px: []u8) -> (max_d: int) {
	positions: [6][4]f32
	record := vm.varying_floats
	varyings := make([]f32, 6 * record, context.temp_allocator)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_vertex(&vm.program, pb, 6, positions[:], varyings, &scratch, {spans = spans, first_vertex = first})
	px: [6][2]f32
	for p, i in positions {
		px[i] = {(p.x / p.w + 1) * 0.5 * W, (1 - p.y / p.w) * 0.5 * H}
	}
	for y in 0 ..< H {
		for x in 0 ..< W {
			c := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
			for tri in 0 ..< 2 {
				l, inside := parity.barycentric(px[tri * 3], px[tri * 3 + 1], px[tri * 3 + 2], c)
				if !inside {continue}
				for k in 0 ..< 4 {
					v := l[0] * varyings[(tri * 3) * record + k] + l[1] * varyings[(tri * 3 + 1) * record + k] + l[2] * varyings[(tri * 3 + 2) * record + k]
					want := int(clamp(v, 0, 1) * 255 + 0.5)
					max_d = max(max_d, abs(want - int(gpu_px[(y * W + x) * 4 + k])))
				}
				break
			}
		}
	}
	return
}

OPLAT_INSTANCE_ID_VS :: `#version 310 es
struct Row { vec4 rect; vec4 color; };
push P {
	readonly Row* rows;
	vec4 size;
} p;
layout(location = 0) out vec4 vColor;
void main() {
	Row r = p.rows[gl_InstanceID];
	vec2 pt;
	if (gl_VertexID == 0 || gl_VertexID == 3) pt = r.rect.xy;
	else if (gl_VertexID == 1) pt = r.rect.xw;
	else if (gl_VertexID == 2 || gl_VertexID == 4) pt = r.rect.zw;
	else pt = r.rect.zy;
	vColor = r.color;
	gl_Position = vec4(2.0 * pt.x / p.size.x - 1.0, 1.0 - 2.0 * pt.y / p.size.y, 0.0, 1.0);
}`

instance_id_check :: proc(g: ^Gpu) -> (max_d: int, ok: bool) {
	vm, verrs, vok := oksl.compile(OPLAT_INSTANCE_ID_VS, {profile = .Glsl, stage = .Vertex})
	defer oksl.destroy(vm)
	fm, ferrs, fok := oksl.compile(OPLAT_VERTEX_ID_FS, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(fm)
	if !vok || !fok {
		fmt.eprint(oksl.format_errors(verrs), oksl.format_errors(ferrs))
		return 0, false
	}
	pipe, err := gpu.pipeline_create(&g.dev, {
		vertex   = make_gpu_shader(vm),
		fragment = make_gpu_shader(fm),
		colors   = {0 = {format = .RGBA8_Unorm}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if err != .None {return 0, false}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	FIRST :: 3
	rows := parity.instance_id_rows(FIRST, parity.INSTANCE_COUNT)
	rbytes := slice.to_bytes(rows)
	copy(g.up_cpu[:len(rbytes)], rbytes)

	P :: struct { rows: u64, size: [4]f32 }
	pv := P{rows = u64(g.up_ptr), size = {W, H, 0, 0}}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))

	gpu.begin(&g.rec)
	pass := gpu.Pass{}
	pass.colors[0] = {texture = g.target_rgba8, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}
	gpu.pass_begin(&g.rec, pass)
	gpu.draw_bytes(&g.rec, pipe, pb, 6, parity.INSTANCE_COUNT, 0, FIRST)
	gpu.pass_end(&g.rec)
	gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_buffer(&g.rec, g.target_rgba8, g.down_ptr)
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	gpu_px := g.down_cpu[:W * H * 4]

	positions: [6][4]f32
	record := vm.varying_floats
	varyings := make([]f32, 6 * record, context.temp_allocator)
	want_px := make([]u8, W * H * 4, context.temp_allocator)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	spans := [1]oksl.Gpu_Span{{base = u64(g.up_ptr), bytes = rbytes}}
	for inst in 0 ..< parity.INSTANCE_COUNT {
		oksl.run_vertex(&vm.program, pb, 6, positions[:], varyings, &scratch, {spans = spans[:], instance = FIRST + inst})
		px: [6][2]f32
		for p, i in positions {
			px[i] = {(p.x / p.w + 1) * 0.5 * W, (1 - p.y / p.w) * 0.5 * H}
		}
		for y in 0 ..< H {
			for x in 0 ..< W {
				c := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
				for tri in 0 ..< 2 {
					l, inside := parity.barycentric(px[tri * 3], px[tri * 3 + 1], px[tri * 3 + 2], c)
					if !inside {continue}
					for k in 0 ..< 4 {
						v := l[0] * varyings[(tri * 3) * record + k] + l[1] * varyings[(tri * 3 + 1) * record + k] + l[2] * varyings[(tri * 3 + 2) * record + k]
						want_px[(y * W + x) * 4 + k] = u8(clamp(v, 0, 1) * 255 + 0.5)
					}
					break
				}
			}
		}
	}
	for i in 0 ..< W * H * 4 {
		max_d = max(max_d, abs(int(want_px[i]) - int(gpu_px[i])))
	}
	return max_d, true
}

sample_mask_check :: proc(g: ^Gpu) -> (max_d: int, ok: bool) {
	m, errs, cok := oksl.compile(parity.SAMPLE_MASK_FS, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(m)
	if !cok {
		fmt.eprint(oksl.format_errors(errs))
		return 0, false
	}
	pipe, err := gpu.pipeline_create(&g.dev, {
		vertex   = g.layer_vs,
		fragment = make_gpu_shader(m),
		colors   = {0 = {format = .RGBA8_Unorm}},
		samples  = 4,
		cull     = .None,
		front    = .Counter_Clockwise,
	})
	if err != .None {
		fmt.eprintfln("sample_mask pipeline failed: %v", err)
		return 0, false
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	gpu.begin(&g.rec)
	pass := gpu.Pass{}
	pass.colors[0] = {texture = g.target_msaa, load = .Clear, store = .Dont_Care, clear = {0, 0, 0, 0}, resolve = g.target_resolve}
	gpu.pass_begin(&g.rec, pass)
	gpu.draw_bytes(&g.rec, pipe, nil, 6, 1, 0, 0)
	gpu.pass_end(&g.rec)
	gpu.barrier(&g.rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_buffer(&g.rec, g.target_resolve, g.down_ptr)
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	t := gpu.submit(&g.rec)
	gpu.wait(&g.dev, t)
	return parity.sample_mask_compare(m, g.down_cpu[:W * H * 4]), true
}

OPLAT_FACING_VS :: `#version 310 es
layout(location = 0) flat out ivec2 vId;
void main() {
	vec4 p[6] = vec4[6](
		vec4(-0.9, 0.8, 0.2, 1.0), vec4(-1.8, -1.6, 1.0, 2.0), vec4(-0.4, -3.2, 3.2, 4.0),
		vec4(0.3, 2.4, 0.9, 3.0), vec4(1.35, -1.2, 0.9, 1.5), vec4(0.1, -0.8, 0.1, 1.0));
	gl_Position = p[gl_VertexID];
	int tri = gl_VertexID / 3;
	vId = ivec2(tri * 1000 - 7, -3001 * (tri + 1));
}`

OPLAT_FACING_FS :: `#version 310 es
precision highp float;
push P { uint comp; } p;
layout(location = 0) flat in ivec2 vId;
layout(location = 0) out float out_c;
void main() {
	vec4 r = vec4(gl_FrontFacing ? 1.0 : -1.0, gl_FragCoord.z, gl_FragCoord.w, float(vId.x) + 2048.0 * float(vId.y));
	out_c = r[p.comp];
}`

facing_checks :: proc(g: ^Gpu, failed: ^int) -> int {
	vm, verrs, vok := oksl.compile(OPLAT_FACING_VS, {profile = .Glsl, stage = .Vertex})
	defer oksl.destroy(vm)
	fm, ferrs, fok := oksl.compile(OPLAT_FACING_FS, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(fm)
	if !vok || !fok {
		fmt.eprint(oksl.format_errors(verrs), oksl.format_errors(ferrs))
		failed^ += 1
		return 1
	}

	positions: [6][4]f32
	record := vm.varying_floats
	varyings := make([]f32, 6 * record, context.temp_allocator)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_vertex(&vm.program, nil, 6, positions[:], varyings, &scratch)
	at := vm.stage_outputs[0].offset
	px: [6][2]f32
	for p, i in positions {
		px[i] = {(p.x / p.w + 1) * 0.5 * W, (1 - p.y / p.w) * 0.5 * H}
	}

	Case :: struct {
		label: string,
		front: gpu.Winding,
		cull:  gpu.Cull,
	}
	cases := [4]Case{
		{"facing ccw/none", .Counter_Clockwise, .None},
		{"facing ccw/back", .Counter_Clockwise, .Back},
		{"facing cw/back", .Clockwise, .Back},
		{"facing cw/front", .Clockwise, .Front},
	}
	P :: struct { comp: u32 }
	pv := P{}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))

	for tc in cases {
		pipe, err := gpu.pipeline_create(&g.dev, {
			vertex   = make_gpu_shader(vm),
			fragment = make_gpu_shader(fm),
			colors   = {0 = {format = .R32_Float}},
			cull     = tc.cull,
			front    = tc.front,
		})
		if err != .None {
			fmt.printfln("%-20s pipeline failed: %v  MISMATCH", tc.label, err)
			failed^ += 1
			continue
		}
		gpu_f := render_f32_4pass(g, pipe, pb, 0)
		gpu.pipeline_destroy(&g.dev, pipe)

		bad, checked, fronts, backs := 0, 0, 0, 0
		worst: f32
		for y in 0 ..< H {
			for x in 0 ..< W {
				c := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
				want := [4]f32{0, 0, 0, 1}
				edge := false
				for tri in 0 ..< 2 {
					a, b, d := px[tri * 3], px[tri * 3 + 1], px[tri * 3 + 2]
					l, _ := parity.barycentric(a, b, d, c)
					if l[0] < -1e-3 || l[1] < -1e-3 || l[2] < -1e-3 {continue}
					if l[0] < 1e-3 || l[1] < 1e-3 || l[2] < 1e-3 {
						edge = true
						break
					}
					area := (b.x - a.x) * (d.y - a.y) - (d.x - a.x) * (b.y - a.y)
					ccw := area < 0
					front := ccw if tc.front == .Counter_Clockwise else !ccw
					culled := (tc.cull == .Back && !front) || (tc.cull == .Front && front)
					if culled {continue}
					z, rw: f32
					for k in 0 ..< 3 {
						p := positions[tri * 3 + k]
						z += l[k] * p.z / p.w
						rw += l[k] / p.w
					}
					ids := transmute([2]i32)[2]f32{varyings[tri * 3 * record + at], varyings[tri * 3 * record + at + 1]}
					want = {1 if front else -1, z, rw, f32(ids.x) + 2048 * f32(ids.y)}
					if front {fronts += 1} else {backs += 1}
				}
				if edge {continue}
				checked += 1
				gf := gpu_f[y * W + x]
				ok := gf.x == want.x && gf.w == want.w
				for k in 1 ..= 2 {
					d := abs(gf[k] - want[k])
					ok &&= d <= 1e-4 * abs(want[k])
					if want.x != 0 {
						worst = max(worst, d / abs(want[k]))
					}
				}
				if !ok {
					if bad < 4 {
						fmt.printfln("  %s (%d, %d): gpu %v, want %v", tc.label, x, y, gf, want)
					}
					bad += 1
				}
			}
		}
		ok := bad == 0 && (tc.cull == .Front || fronts > 0 || tc.front == .Clockwise)
		if !ok {failed^ += 1}
		fmt.printfln("%-20s %d px (%d front, %d back), worst %.3g, mismatches %d  %s",
			tc.label, checked, fronts, backs, worst, bad, "ok" if ok else "MISMATCH")
	}
	return len(cases)
}

// ---- Bound format & layer checks --------------------------------------------------------

OPLAT_BOUND_FMT_FRAG :: `#version 310 es
precision highp float;
push P {
	readonly vec4* q;
	texture2D s;
	sampler smp;
	uint comp;
} p;
layout(location = 0) out float o;
void main() {
	ivec2 px = ivec2(gl_FragCoord.xy);
	vec4 c = p.q[px.y * 256 + px.x];
	vec4 r = textureLod(p.s, p.smp, c.xy, c.z);
	o = r[p.comp];
}`

OPLAT_BOUND_FETCH_FRAG :: `#version 310 es
precision highp float;
precision highp int;
push P {
	readonly ivec4* q;
	texture2D s;
	sampler smp;
	uint comp;
} p;
layout(location = 0) out float o;
void main() {
	ivec2 px = ivec2(gl_FragCoord.xy);
	ivec4 c = p.q[px.y * 256 + px.x];
	vec4 r = texelFetch(p.s, c.xy, c.z);
	o = r[p.comp];
}`

OPLAT_BOUND_LAYERS_FRAG :: `#version 310 es
precision highp float;
push P {
	readonly vec4* q;
	texture2DArray s;
	sampler smp;
	uint comp;
} p;
layout(location = 0) out float o;
void main() {
	ivec2 px = ivec2(gl_FragCoord.xy);
	vec4 c = p.q[px.y * 256 + px.x];
	vec4 r;
	if (c.z <= -1000.0) {
		r = texelFetch(p.s, ivec3(c.xyw), int(-1000.0 - c.z));
	} else {
		r = textureLod(p.s, p.smp, c.xyw, c.z);
	}
	o = r[p.comp];
}`

Query_Push :: struct {
	q:    u64,
	s:    u32,
	smp:  u32,
	comp: u32,
	_pad: u32,
}

query_pipeline_create :: proc(g: ^Gpu, m: ^oksl.Module) -> (gpu.Graphics_Pipeline, gpu.Error) {
	return gpu.pipeline_create(&g.dev, {
		vertex   = g.layer_vs,
		fragment = make_gpu_shader(m),
		colors   = {0 = {format = .R32_Float}},
		cull     = .None,
		front    = .Counter_Clockwise,
	})
}

query_draw :: proc(g: ^Gpu, pipe: gpu.Graphics_Pipeline, q_ptr: gpu.Gpu_Ptr, tex: gpu.Texture, smp: gpu.Sampler) -> [][4]f32 {
	pv := Query_Push{q = u64(q_ptr), s = u32(tex), smp = u32(smp)}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))
	return render_f32_4pass(g, pipe, pb, int(offset_of(Query_Push, comp)))
}

query_cpu :: proc(g: ^Gpu, m: ^oksl.Module, q_ptr: gpu.Gpu_Ptr, q_bytes: []u8, tex: gpu.Texture, smp: gpu.Sampler, scratch: ^oksl.Scratch) -> [][4]f32 {
	pv := Query_Push{q = u64(q_ptr), s = u32(tex), smp = u32(smp)}
	pb := slice.bytes_from_ptr(&pv, size_of(pv))
	out := make([][4]f32, W * H, context.temp_allocator)
	tmp := make([][4]f32, W * H, context.temp_allocator)
	spans := [1]oksl.Gpu_Span{{base = u64(q_ptr), bytes = q_bytes}}
	for comp in 0 ..< 4 {
		pv.comp = u32(comp)
		oksl.run_f32(&m.program, pb, W, H, tmp, scratch, {spans = spans[:], textures = g.cpu_texs[:], samplers = oksl.OPLAT_SAMPLERS[:]})
		for i in 0 ..< W * H {
			out[i][comp] = tmp[i][0]
		}
	}
	return out
}

to_gpu_sampler :: proc(filter: oksl.Channel_Filter, wrap: [2]oksl.Channel_Wrap) -> gpu.Sampler {
	return gpu.sampler({
		filter    = .Nearest if filter == .Nearest else .Linear,
		address_u = .Repeat if wrap[0] == .Repeat else .Clamp,
		address_v = .Repeat if wrap[1] == .Repeat else .Clamp,
	})
}

to_gpu_format :: proc(cf: oksl.Channel_Format) -> (gpu.Format, int) {
	#partial switch cf {
	case .Rgba8:   return .RGBA8_Unorm, 4
	case .Gray8:   return .R8_Unorm, 1
	case .Gray16:  return .R16_Unorm, 2
	case .Rgba16f: return .RGBA16_Float, 8
	case .F32:     return .R32_Float, 4
	}
	return .Invalid, 0
}

make_r32f_fmt_levels :: proc() -> [parity.BOUND_FMT_LEVELS][]u8 {
	state := u32(99887)
	next :: proc(s: ^u32) -> f32 {
		s^ = s^ * 1664525 + 1013904223
		return f32(i32(s^ >> 8) & 0xFFFF - 0x8000) / 8192.0
	}
	lvls: [parity.BOUND_FMT_LEVELS][]u8
	for l in 0 ..< parity.BOUND_FMT_LEVELS {
		w, h := parity.bound_fmt_size(l)
		fl := make([]f32, w * h)
		for &v in fl {v = next(&state)}
		lvls[l] = slice.to_bytes(fl)
	}
	return lvls
}

bound_formats_check :: proc(g: ^Gpu, scratch: ^oksl.Scratch, failed: ^int) -> int {
	m, errs, ok := oksl.compile(OPLAT_BOUND_FMT_FRAG, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(m)
	if !ok {
		fmt.println(oksl.format_errors(errs, context.temp_allocator))
		failed^ += 1
		return 1
	}
	pipe, perr := query_pipeline_create(g, m)
	if perr != .None {
		fmt.printfln("bound_formats pipeline failed: %v", perr)
		failed^ += 1
		return 1
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	// Upload queries to a persistent Gpu_Only slab (since g.up_cpu is reused by texture uploads).
	qbytes := size_of(parity.bound_fmt_queries)
	q_slab, qerr := gpu.slab_create(&g.dev, .Gpu_Only, qbytes)
	if qerr != .None {failed^ += 1; return 1}
	defer gpu.slab_destroy(&g.dev, q_slab)
	q_ptr := gpu.slab_gpu(&g.dev, q_slab)

	q_cpu := slice.clone(parity.bound_fmt_queries[:], context.temp_allocator)
	if IS_METAL {
		for &x in q_cpu {x.z = parity.metal_lod(x.z)}
	}
	q_src_bytes := slice.to_bytes(parity.bound_fmt_queries[:])
	copy(g.up_cpu[:qbytes], q_src_bytes)
	gpu.begin(&g.rec)
	gpu.copy_buffer_to_buffer(&g.rec, g.up_ptr, q_ptr, qbytes)
	gpu.barrier(&g.rec, {.Copy}, {.Fragment})
	gpu.wait(&g.dev, gpu.submit(&g.rec))

	// Create 4 BOUND_FORMATS textures + 1 R32_Float texture (all BOUND_FMT_LEVELS mips).
	texs: [5]gpu.Texture
	defer for tx in texs {
		if tx != 0 {gpu.texture_destroy(&g.dev, tx)}
	}
	formats := parity.BOUND_FORMATS
	for fi in 0 ..< 4 {
		gf, tb := to_gpu_format(formats[fi])
		tx, terr := gpu.texture_create(&g.dev, {width = parity.BOUND_FMT_W, height = parity.BOUND_FMT_H, format = gf, usage = {.Sampled}, levels = parity.BOUND_FMT_LEVELS})
		if terr == .Missing_Feature {
			fmt.printfln("%-20s %v skipped (.Missing_Feature on %s)", "bound_formats", formats[fi], g.dev.name)
			continue
		} else if terr != .None {
			fmt.printfln("bound_formats texture_create %v failed: %v", formats[fi], terr)
			failed^ += 1
			continue
		}
		texs[fi] = tx
		Fmt_Ctx :: struct { fi: int }
		fctx := Fmt_Ctx{fi}
		upload_texture_levels(g, tx, tb, parity.BOUND_FMT_W, parity.BOUND_FMT_H, parity.BOUND_FMT_LEVELS, 1, proc(p: rawptr, l, _: int) -> []u8 {
			return parity.bound_fmt_texels[(^Fmt_Ctx)(p).fi][l]
		}, &fctx)
		register_cpu_tex(g, tx, parity.bound_fmt_image(fi, .Nearest, {.Clamp, .Clamp}))
	}

	r32_lvls := make_r32f_fmt_levels()
	defer for l in 0 ..< parity.BOUND_FMT_LEVELS {delete(r32_lvls[l])}
	if tx, terr := gpu.texture_create(&g.dev, {width = parity.BOUND_FMT_W, height = parity.BOUND_FMT_H, format = .R32_Float, usage = {.Sampled}, levels = parity.BOUND_FMT_LEVELS}); terr == .None {
		texs[4] = tx
		R32_Ctx :: struct { lvls: ^[parity.BOUND_FMT_LEVELS][]u8 }
		rctx := R32_Ctx{&r32_lvls}
		upload_texture_levels(g, tx, 4, parity.BOUND_FMT_W, parity.BOUND_FMT_H, parity.BOUND_FMT_LEVELS, 1, proc(p: rawptr, l, _: int) -> []u8 {
			return (^R32_Ctx)(p).lvls[l]
		}, &rctx)
		cpu_lvls := make([]oksl.Channel_Level, parity.BOUND_FMT_LEVELS - 1, context.temp_allocator)
		for i in 0 ..< len(cpu_lvls) {
			w, h := parity.bound_fmt_size(i + 1)
			cpu_lvls[i] = {texels = r32_lvls[i + 1], width = w, height = h}
		}
		register_cpu_tex(g, tx, {format = .F32, components = 1, data = slice.reinterpret([]f32, r32_lvls[0]), width = parity.BOUND_FMT_W, height = parity.BOUND_FMT_H, levels = cpu_lvls})
	}

	checks := 0
	wraps := parity.BOUND_FMT_WRAPS
	for fi in 0 ..< 4 {
		if texs[fi] == 0 {continue}
		for filter in oksl.Channel_Filter {
			for wrap in wraps {
				smp := to_gpu_sampler(filter, wrap)
				gpu_f := query_draw(g, pipe, q_ptr, texs[fi], smp)
				cpu_f := query_cpu(g, m, q_ptr, slice.to_bytes(q_cpu), texs[fi], smp, scratch)
				span: f32 = 8.0 if formats[fi] == .Rgba16f else 1.0
				max_mag: f32 = 4.0 if formats[fi] == .Rgba16f else 1.0
				tol := sampling_tolerance(g.limits, formats[fi], filter, true, span, max_mag)
				detail, bf_ok := compare_bound(gpu_f, cpu_f, tol)
				if !bf_ok {failed^ += 1}
				checks += 1
				fmt.printfln("%-20s %v %v %v: %s  %s", "bound_formats", formats[fi], filter, wrap, detail, "ok" if bf_ok else "MISMATCH")
			}
		}
	}

	if texs[4] != 0 {
		for wrap in wraps {
			smp := to_gpu_sampler(.Nearest, wrap)
			gpu_f := query_draw(g, pipe, q_ptr, texs[4], smp)
			cpu_f := query_cpu(g, m, q_ptr, slice.to_bytes(q_cpu), texs[4], smp, scratch)
			r32_tol := sampling_tolerance(g.limits, .F32, .Nearest, true, 8.0, 4.0)
			detail, bf_ok := compare_bound(gpu_f, cpu_f, r32_tol)
			if !bf_ok {failed^ += 1}
			checks += 1
			fmt.printfln("%-20s R32F Nearest %v: %s  %s", "bound_formats", wrap, detail, "ok" if bf_ok else "MISMATCH")
		}
	}

	return checks + bound_fetch_check(g, texs, scratch, failed)
}

compare_bound :: proc(gpu_f, cpu_f: [][4]f32, tol: f32) -> (string, bool) {
	worst: f32
	exact, bad := 0, 0
	for i in 0 ..< W * H {
		for k in 0 ..< 4 {
			g, c := gpu_f[i][k], cpu_f[i][k]
			d := abs(g - c)
			if g == c {exact += 1}
			if !(d <= tol) {bad += 1}
			worst = max(worst, d)
		}
	}
	return fmt.tprintf("worst %.3g, exact %.2f%%, over %.2g: %d", worst, 100 * f64(exact) / f64(W * H * 4), tol, bad), bad == 0
}

bound_fetch_check :: proc(g: ^Gpu, texs: [5]gpu.Texture, scratch: ^oksl.Scratch, failed: ^int) -> int {
	m, errs, ok := oksl.compile(OPLAT_BOUND_FETCH_FRAG, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(m)
	if !ok {
		fmt.println(oksl.format_errors(errs, context.temp_allocator))
		failed^ += 1
		return 1
	}
	pipe, perr := query_pipeline_create(g, m)
	if perr != .None {
		fmt.printfln("bound_fetch pipeline failed: %v", perr)
		failed^ += 1
		return 1
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	qbytes := size_of(parity.bound_fetch_queries)
	q_slab, qerr := gpu.slab_create(&g.dev, .Gpu_Only, qbytes)
	if qerr != .None {failed^ += 1; return 1}
	defer gpu.slab_destroy(&g.dev, q_slab)
	q_ptr := gpu.slab_gpu(&g.dev, q_slab)
	q_bytes := slice.to_bytes(parity.bound_fetch_queries[:])
	copy(g.up_cpu[:qbytes], q_bytes)
	gpu.begin(&g.rec)
	gpu.copy_buffer_to_buffer(&g.rec, g.up_ptr, q_ptr, qbytes)
	gpu.barrier(&g.rec, {.Copy}, {.Fragment})
	gpu.wait(&g.dev, gpu.submit(&g.rec))

	smps := [2]struct { name: string, s: gpu.Sampler }{
		{"Linear+Clamp", g.smp_lin_clamp},
		{"Nearest+Repeat", gpu.sampler({filter = .Nearest, address_u = .Repeat, address_v = .Repeat})},
	}
	formats := parity.BOUND_FORMATS
	checks := 0
	for si in 0 ..< len(smps) {
		for fi in 0 ..< 4 {
			if texs[fi] == 0 {continue}
			gpu_f := query_draw(g, pipe, q_ptr, texs[fi], smps[si].s)
			cpu_f := query_cpu(g, m, q_ptr, q_bytes, texs[fi], smps[si].s, scratch)
			bad := 0
			for i in 0 ..< W * H {
				q := parity.bound_fetch_queries[i]
				lw, lh := parity.bound_fmt_size(int(clamp(q.z, 0, parity.BOUND_FMT_LEVELS - 1)))
				inside := q.z >= 0 && q.z < parity.BOUND_FMT_LEVELS && q.x >= 0 && q.y >= 0 && int(q.x) < lw && int(q.y) < lh
				gp, cp := gpu_f[i], cpu_f[i]
				match := true
				if inside {
					for k in 0 ..< 4 {match &&= abs(gp[k] - cp[k]) <= 1e-3}
				} else {
					match = transmute([4]u32)gp == {} && transmute([4]u32)cp == {}
				}
				if !match {bad += 1}
			}
			bf_ok := bad == 0
			if !bf_ok {failed^ += 1}
			checks += 1
			fmt.printfln("%-20s %v %s: mismatches %d  %s", "bound_fetch", formats[fi], smps[si].name, bad, "ok" if bf_ok else "MISMATCH")
		}
	}
	if texs[4] != 0 {
		gpu_f := query_draw(g, pipe, q_ptr, texs[4], g.smp_near_clamp)
		cpu_f := query_cpu(g, m, q_ptr, q_bytes, texs[4], g.smp_near_clamp, scratch)
		bad := 0
		for i in 0 ..< W * H {
			q := parity.bound_fetch_queries[i]
			lw, lh := parity.bound_fmt_size(int(clamp(q.z, 0, parity.BOUND_FMT_LEVELS - 1)))
			inside := q.z >= 0 && q.z < parity.BOUND_FMT_LEVELS && q.x >= 0 && q.y >= 0 && int(q.x) < lw && int(q.y) < lh
			gp, cp := gpu_f[i], cpu_f[i]
			match := true
			if inside {
				for k in 0 ..< 4 {match &&= abs(gp[k] - cp[k]) <= 1e-6}
			} else {
				match = transmute([4]u32)gp == {} && transmute([4]u32)cp == {}
			}
			if !match {bad += 1}
		}
		bf_ok := bad == 0
		if !bf_ok {failed^ += 1}
		checks += 1
		fmt.printfln("%-20s R32F Nearest+Clamp: mismatches %d  %s", "bound_fetch", bad, "ok" if bf_ok else "MISMATCH")
	}
	return checks
}

bound_layers_check :: proc(g: ^Gpu, scratch: ^oksl.Scratch, failed: ^int) -> int {
	m, errs, ok := oksl.compile(OPLAT_BOUND_LAYERS_FRAG, {profile = .Glsl, stage = .Fragment})
	defer oksl.destroy(m)
	if !ok {
		fmt.println(oksl.format_errors(errs, context.temp_allocator))
		failed^ += 1
		return 1
	}
	pipe, perr := query_pipeline_create(g, m)
	if perr != .None {
		fmt.printfln("bound_layers pipeline failed: %v", perr)
		failed^ += 1
		return 1
	}
	defer gpu.pipeline_destroy(&g.dev, pipe)

	qbytes := size_of(parity.bound_layer_queries)
	q_slab, qerr := gpu.slab_create(&g.dev, .Gpu_Only, qbytes)
	if qerr != .None {failed^ += 1; return 1}
	defer gpu.slab_destroy(&g.dev, q_slab)
	q_ptr := gpu.slab_gpu(&g.dev, q_slab)

	q_cpu := slice.clone(parity.bound_layer_queries[:], context.temp_allocator)
	if IS_METAL {
		for &x in q_cpu {x.z = parity.metal_lod(x.z)}
	}
	copy(g.up_cpu[:qbytes], slice.to_bytes(parity.bound_layer_queries[:]))
	gpu.begin(&g.rec)
	gpu.copy_buffer_to_buffer(&g.rec, g.up_ptr, q_ptr, qbytes)
	gpu.barrier(&g.rec, {.Copy}, {.Fragment})
	gpu.wait(&g.dev, gpu.submit(&g.rec))

	formats := parity.BOUND_FORMATS
	checks := 0
	for fi in 0 ..< 4 {
		gf, tb := to_gpu_format(formats[fi])
		tex, terr := gpu.texture_create(&g.dev, {width = parity.BOUND_FMT_W, height = parity.BOUND_FMT_H, format = gf, usage = {.Sampled}, levels = parity.BOUND_FMT_LEVELS, layers = parity.BOUND_LAYERS})
		if terr == .Missing_Feature {
			fmt.printfln("%-20s %v skipped (.Missing_Feature on %s)", "bound_layers", formats[fi], g.dev.name)
			continue
		} else if terr != .None {
			fmt.printfln("bound_layers texture_create %v failed: %v", formats[fi], terr)
			failed^ += 1
			continue
		}
		Layer_Ctx :: struct { fi: int }
		lctx := Layer_Ctx{fi}
		upload_texture_levels(g, tex, tb, parity.BOUND_FMT_W, parity.BOUND_FMT_H, parity.BOUND_FMT_LEVELS, parity.BOUND_LAYERS, proc(p: rawptr, l, layer: int) -> []u8 {
			return parity.bound_layer_texels[(^Layer_Ctx)(p).fi][layer][l]
		}, &lctx)
		register_cpu_tex(g, tex, parity.bound_layer_image(fi, .Nearest, {.Clamp, .Clamp}))

		for filter in oksl.Channel_Filter {
			for wrap in ([2][2]oksl.Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Clamp}}) {
				smp := to_gpu_sampler(filter, wrap)
				gpu_f := query_draw(g, pipe, q_ptr, tex, smp)
				cpu_f := query_cpu(g, m, q_ptr, slice.to_bytes(q_cpu), tex, smp, scratch)
				span: f32 = 8.0 if formats[fi] == .Rgba16f else 1.0
				max_mag: f32 = 4.0 if formats[fi] == .Rgba16f else 1.0
				tol := sampling_tolerance(g.limits, formats[fi], filter, true, span, max_mag)
				detail, bl_ok := compare_bound(gpu_f, cpu_f, tol)
				if !bl_ok {failed^ += 1}
				checks += 1
				fmt.printfln("%-20s %v %v %v: %s  %s", "bound_layers", formats[fi], filter, wrap, detail, "ok" if bl_ok else "MISMATCH")
			}
		}
		gpu.texture_destroy(&g.dev, tex)
	}
	return checks
}
