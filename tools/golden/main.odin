// Golden snapshots of what oksl produces, for refactors that should not
// change it (or should change only what they say).
//
//     odin run tools/golden -- snapshot out_dir
//     odin run tools/golden -- compare ref_dir out_dir
//
// `snapshot` writes out_dir/corpus.tsv, one line per generated case (every
// built-in over every combination of argument types, every operator over
// every pair of types, compound assignments, increments, constructors and
// ?:): the diagnostics, or the result type, hashes of the SPIR-V, MSL and
// interpreter code, and a hash of the CPU result with the value folded into
// the output colour. Per shader in testdata/ and demo/media/ it writes the
// .spv, the .metal, a float CPU render (.f32) and the reflection the host
// sees (.reflect), or the diagnostics (.errors).
//
// `compare` reports, per kind of output, which cases and files differ;
// it exits 1 when anything does.
package golden

import "core:fmt"
import "core:hash"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import oksl "../.."

Arg :: struct {
	name, decl: string,
}

// Locals computed from the coordinate (not constant-foldable), and two
// literals.
POOL := []Arg {
	{"f1", "float f1 = p.x * 0.37 - 1.1;"},
	{"f2", "float2 f2 = p * 0.29 - 0.6;"},
	{"f3", "float3 f3 = float3(p.x * 0.21 - 0.4, p.y * 0.7 - 0.9, 0.3 - p.x * 0.05);"},
	{"f4", "float4 f4 = float4(p.x * 0.1, -p.y, 0.75, p.x * p.y * 0.03 - 0.2);"},
	{"i1", "int i1 = int(p.x) - 3;"},
	{"i3", "int3 i3 = int3(int(p.x) - 4, int(p.y) * 7 - 5, 9 - int(p.x) * 3);"},
	{"u1", "uint u1 = uint(p.x) * 3u + 1u;"},
	{"u2", "uint2 u2 = uint2(uint(p.x) + 2u, uint(p.y) * 5u);"},
	{"b1", "bool b1 = p.x > 3.5;"},
	{"b3", "bool3 b3 = bool3(p.x > 2.0, p.y > 1.0, p.x < 6.0);"},
	{"m2", "float2x2 m2 = float2x2(p.x * 0.2 - 0.3, 0.5, p.y - 1.2, 0.25 + p.x * 0.1);"},
	{"m3", "float3x3 m3 = float3x3(p.x * 0.2, 0.5, -0.3, p.y, 1.0, 0.25, 0.7, p.x * 0.05 - 0.1, 0.4);"},
	{"m23", "float2x3 m23 = float2x3(p.x * 0.1, 0.2, 0.3, -0.4, p.y, 0.6);"},
	{"2", ""},
	{"0.5", ""},
}

// The variables of POOL (assignable), and the subset for three arguments.
VARIABLES :: 13
POOL3 := []int{0, 1, 2, 4, 5, 6, 8, 9, 10, 14}

BUILTINS := []string {
	"radians", "degrees", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
	"pow", "exp", "log", "exp2", "log2", "sqrt", "inversesqrt", "abs", "sign", "floor", "ceil", "fract", "trunc", "round",
	"roundEven", "mod", "min", "max", "clamp", "mix", "step", "smoothstep", "isnan", "isinf", "length", "distance", "dot",
	"cross", "normalize", "faceforward", "reflect", "refract", "matrixCompMult", "outerProduct", "transpose", "determinant",
	"inverse", "lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual", "equal", "notEqual", "any", "all", "not",
	"dFdx", "dFdy", "fwidth", "floatBitsToInt", "floatBitsToUint", "intBitsToFloat", "uintBitsToFloat", "saturate",
}

BINOPS := []string{"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "&&", "||", "^^", "==", "!=", "<", ">", "<=", ">="}
COMPOUND := []string{"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}
UNARY := []string{"-", "!", "~", "+"}
CTORS := []string {
	"float", "int", "uint", "bool", "float2", "float3", "float4", "int2", "int3", "uint2", "uint3", "bool2", "bool3",
	"float2x2", "float3x3", "float2x3", "float3x2",
}

// Corpus columns after the case: "ok" type spv msl vm cpu, or "error" text.
COLUMNS :: [?]string{"result", "type", "spv", "msl", "vm", "cpu"}

out: strings.Builder

main :: proc() {
	args := os.args[1:]
	switch {
	case len(args) == 2 && args[0] == "snapshot":
		snapshot(args[1])
	case len(args) == 3 && args[0] == "compare":
		if !compare(args[1], args[2]) {
			os.exit(1)
		}
	case:
		fmt.eprintln("usage: golden snapshot out_dir | golden compare ref_dir out_dir")
		os.exit(1)
	}
}

snapshot :: proc(dir: string) {
	_ = os.make_directory(dir)
	out = strings.builder_make()
	files(dir)
	corpus()
	_ = os.write_entire_file(fmt.tprintf("%s/corpus.tsv", dir), out.buf[:])
	fmt.printfln("%s: %d cases", dir, strings.count(strings.to_string(out), "\n"))
}

// ---- generated cases --------------------------------------------------------------------

decls :: proc(sb: ^strings.Builder) {
	for a in POOL {
		if a.decl != "" {
			fmt.sbprintf(sb, "\t%s\n", a.decl)
		}
	}
}

decl_type :: proc(a: Arg) -> string {
	return a.decl[:strings.index_byte(a.decl, ' ')]
}

// A float4 made from `r`, a value of the SkSL type named `t`.
fold :: proc(t: string) -> string {
	switch t {
	case "float":
		return "float4(r, r * 2.0, -r, 1.0)"
	case "int", "uint":
		return "float4(float(r), 0.0, 0.0, 1.0)"
	case "bool":
		return "float4(r ? 1.0 : 0.0, 0.0, 0.0, 1.0)"
	case "float2":
		return "float4(r, r.yx)"
	case "float3":
		return "float4(r, 1.0)"
	case "float4":
		return "r"
	}
	if strings.has_prefix(t, "float") && strings.contains(t, "x") {
		// float<C>x<R>
		cols := int(t[5] - '0')
		return fmt.tprintf("float4(r[0].xy, r[%d].xy) + float4(r[0][1])", cols - 1)
	}
	n := int(t[len(t) - 1] - '0')
	ft := fmt.tprintf("float%d", n)
	conv := fmt.tprintf("%s(r)", ft)
	if strings.has_prefix(t, "bool") {
		conv = fmt.tprintf("mix(%s(0.0), %s(1.0), r)", ft, ft)
	}
	switch n {
	case 2:
		return fmt.tprintf("float4(%s, 0.5, 1.0)", conv)
	case 3:
		return fmt.tprintf("float4(%s, 1.0)", conv)
	}
	return conv
}

code_hashes :: proc(m: ^oksl.Module) -> string {
	spv := hash.fnv64a(slice.to_bytes(m.spirv))
	msl := hash.fnv64a(transmute([]u8)m.msl)
	vm: u64 = 0xcbf29ce484222325
	for in_ in m.program.code {
		fields := [8]i64{i64(in_.op), i64(in_.n), i64(in_.k), i64(in_.dst), i64(in_.a), i64(in_.b), i64(in_.c), i64(in_.d)}
		vm = hash.fnv64a(slice.to_bytes(fields[:]), vm)
	}
	return fmt.tprintf("%x\t%x\t%x", spv, msl, vm)
}

// ---- shader files -----------------------------------------------------------------------

GOLDEN_TEX_SIZE :: 64

golden_make_textures :: proc(allocator := context.allocator) -> (tex2d: oksl.Channel_Image, tex_arr: oksl.Channel_Image) {
	make_px :: proc(w, h, layers, seed: int, allocator := context.allocator) -> []u8 {
		px := make([]u8, w * h * layers * 4, allocator)
		for l in 0 ..< layers {
			for y in 0 ..< h {
				for x in 0 ..< w {
					on := ((x / 8) + (y / 8) + l) % 2 == 0
					off := ((l * h + y) * w + x) * 4
					px[off + 0] = u8((x * 255) / max(w, 1))
					px[off + 1] = u8((y * 255) / max(h, 1))
					px[off + 2] = u8((seed * 63 + (230 if on else 51)) & 255)
					px[off + 3] = 255
				}
			}
		}
		return px
	}
	tex2d = {
		format = .Rgba8,
		pixels = make_px(GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 1, 1, allocator),
		width  = GOLDEN_TEX_SIZE,
		height = GOLDEN_TEX_SIZE,
		wrap   = {.Repeat, .Repeat},
		filter = .Linear,
	}
	arr_lvls := make([]oksl.Channel_Level, 2, allocator)
	arr_lvls[0] = {texels = make_px(32, 32, 3, 2, allocator), width = 32, height = 32}
	arr_lvls[1] = {texels = make_px(16, 16, 3, 2, allocator), width = 16, height = 16}
	tex_arr = {
		format = .Rgba8,
		pixels = make_px(GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 3, 2, allocator),
		width  = GOLDEN_TEX_SIZE,
		height = GOLDEN_TEX_SIZE,
		layers = 3,
		levels = arr_lvls,
		wrap   = {.Repeat, .Repeat},
		filter = .Linear,
	}
	return
}

write_golden_push_value :: proc(dst: []u8, name: string, size: int) {
	write_slice :: proc(dst: []u8, v: $T, size: int) {
		val := v
		b := slice.bytes_from_ptr(&val, size_of(T))
		n := min(len(dst), min(size, len(b)))
		copy(dst[:n], b[:n])
	}
	switch name {
	case "iResolution":
		write_slice(dst, [3]f32{96, 54, 1}, size)
	case "iTime":
		write_slice(dst, f32(1.5), size)
	case "uSpeed":
		write_slice(dst, f32(0.5), size)
	case "uScale":
		write_slice(dst, f32(1.5), size)
	case "uTint":
		write_slice(dst, [3]f32{1, 0.9, 0.8}, size)
	case "uPalette":
		write_slice(dst, [2][4]f32{{1, 0.2, 0.2, 1}, {0.2, 1, 0.2, 1}}, size)
	case "uRot":
		write_slice(dst, [4]f32{0.8, 0.6, -0.6, 0.8}, size)
	case "uMode":
		write_slice(dst, i32(1), size)
	case "uInvert":
		write_slice(dst, u32(0), size)
	case "uDt":
		write_slice(dst, f32(0.25), size)
	case "uCount":
		write_slice(dst, i32(64), size)
	case "ky":
		write_slice(dst, [4]i32{13933, 46871, 4732, 1081344}, size)
	case "ku":
		write_slice(dst, [4]i32{-7509, -25259, 32768, 33685504}, size)
	case "kv":
		write_slice(dst, [4]i32{32768, -29763, -3005, 255}, size)
	case "size":
		write_slice(dst, [4]i32{32, 16, 32, 32 * 16}, size)
	}
}

pack_golden_push :: proc(
	m:       ^oksl.Module,
	tex2d:   oksl.Channel_Image,
	tex_arr: oksl.Channel_Image,
	img_w:   int,
	img_h:   int,
) -> (
	push:     []u8,
	run_opts: oksl.Run_Options,
	buf_list: [dynamic][]u32,
	img_list: [dynamic]oksl.Storage_Image,
	ro_bufs:  [dynamic]bool,
	ro_imgs:  [dynamic]bool,
) {
	push = slice.to_bytes(make([]u32, (m.push.size + 3) / 4, context.temp_allocator))
	spans := make([dynamic]oksl.Gpu_Span, context.temp_allocator)
	textures := make([dynamic]oksl.Channel_Image, context.temp_allocator)
	append(&textures, tex2d, tex_arr)
	ch_idx := 0
	for f, fi in m.push.fields {
		switch f.kind {
		case .Value:
			write_golden_push_value(push[f.offset:], f.name, f.size)
		case .Pointer:
			words := make([]u32, 1024, context.temp_allocator)
			if m.stage == .Fragment && f.name == "mat" {
				// pointee_handles.frag Mat: albedo=0, smp=0, tint={1,0.8,0.6,1} at +16
				tint := [4]f32{1, 0.8, 0.6, 1}
				copy(slice.to_bytes(words[4:8]), slice.bytes_from_ptr(&tint, 16))
			} else {
				for &w, i in words {
					w = transmute(u32)(f32(((fi * 29 + i * 37 + 11) % 255) + 1) / 64.0)
				}
			}
			base := u64(0x10000 * (len(spans) + 1))
			copy(push[f.offset:f.offset + 8], slice.bytes_from_ptr(&base, 8))
			append(&spans, oksl.Gpu_Span{base = base, bytes = slice.to_bytes(words)})
			append(&buf_list, words)
			append(&ro_bufs, f.readonly)
		case .Texture:
			h := u32(1 if ch_idx in m.channel_arrays else 0)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&h, 4))
			ch_idx += 1
		case .Sampler:
			h := u32(0)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&h, 4))
		case .Image:
			ii := len(img_list)
			tb := 4
			#partial switch f.format {
			case .Rgba16f:
				tb = 8
			case .Rgba32f:
				tb = 16
			}
			data := make([]u8, img_w * img_h * tb, context.temp_allocator)
			switch f.format {
			case .None:
			case .Rgba8:
				for &b, i in data {
					b = u8((ii * 53 + i * 41 + 17) & 255)
				}
			case .Rgba16f:
				u16s := slice.reinterpret([]u16, data)
				for &h, i in u16s {
					h = u16(0x3800 + ((ii * 31 + i * 19) & 0x07ff))
				}
			case .Rgba32f, .R32f:
				f32s := slice.reinterpret([]f32, data)
				for &v, i in f32s {
					v = f32((ii * 23 + i * 43 + 7) % 256) / 255.0
				}
			case .R32ui, .R32i:
				u32s := slice.reinterpret([]u32, data)
				for &v, i in u32s {
					v = u32((ii * 13 + i * 17 + 5) & 1023)
				}
			}
			h := u32(ii)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&h, 4))
			append(&img_list, oksl.Storage_Image{data = data, width = img_w, height = img_h, format = f.format})
			append(&ro_imgs, f.readonly)
		}
	}
	run_opts = {
		spans    = spans[:],
		textures = textures[:],
		samplers = oksl.OPLAT_SAMPLERS[:],
		images   = img_list[:],
	}
	return
}

cpu_hash :: proc(m: ^oksl.Module) -> string {
	block := slice.to_bytes(make([]u32, (m.block_size + 3) / 4, context.temp_allocator))[:m.block_size]
	oksl.write_builtins(block, {resolution = {8, 2, 1}, time = 1.25})
	fp: oksl.Fixed_Push
	push, run_opts := oksl.fixed_push(&fp, m, block)
	px := make([][4]f32, 16, context.temp_allocator)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_f32(&m.program, push, 8, 2, px, &scratch, run_opts)
	return fmt.tprintf("%x", hash.fnv64a(slice.to_bytes(px)))
}

one_line :: proc(errs: []oksl.Error) -> string {
	text := strings.trim_space(oksl.format_errors(errs, context.temp_allocator))
	return strings.join(strings.split_lines(text, context.temp_allocator), " | ", context.temp_allocator)
}

// Compiles `expr` (after `prefix` statements) in a shader declaring the
// pool. A valid expression's type comes from the diagnostic for assigning
// it to a struct; it is then compiled again with its value folded into the
// output and run.
expr_case :: proc(key, expr: string, prefix := "") {
	sb := strings.builder_make(context.temp_allocator)
	fmt.sbprint(&sb, "struct Zz { float z; };\nhalf4 main(float2 p) {\n")
	decls(&sb)
	fmt.sbprintf(&sb, "\t%s\n\tZz r = %s;\n\treturn half4(0);\n}}\n", prefix, expr)
	m, errs, ok := oksl.compile(strings.to_string(sb))
	t := ""
	if !ok {
		e0 := errs[0]
		if len(errs) == 1 && e0.code == .Init_Mismatch && e0.name == "r" && e0.a == "Zz" {
			t = strings.clone(e0.b, context.temp_allocator)
		} else {
			fmt.sbprintf(&out, "%s\terror\t%s\n", key, one_line(errs))
			oksl.destroy(m)
			return
		}
	}
	oksl.destroy(m)
	sb2 := strings.builder_make(context.temp_allocator)
	fmt.sbprint(&sb2, "half4 main(float2 p) {\n")
	decls(&sb2)
	fmt.sbprintf(&sb2, "\t%s\n\t%s r = %s;\n\treturn %s;\n}}\n", prefix, t, expr, fold(t))
	m2, errs2, ok2 := oksl.compile(strings.to_string(sb2))
	if ok2 {
		fmt.sbprintf(&out, "%s\tok\t%s\t%s\t%s\n", key, t, code_hashes(m2), cpu_hash(m2))
	} else {
		fmt.sbprintf(&out, "%s\terror\tfolding %s failed: %s\n", key, t, one_line(errs2))
	}
	oksl.destroy(m2)
}

corpus :: proc() {
	for b in BUILTINS {
		expr_case(fmt.tprintf("%s()", b), fmt.tprintf("%s()", b))
		for a in POOL {
			e := fmt.tprintf("%s(%s)", b, a.name)
			expr_case(e, e)
		}
		for a in POOL {
			for c in POOL {
				e := fmt.tprintf("%s(%s, %s)", b, a.name, c.name)
				expr_case(e, e)
				free_all(context.temp_allocator)
			}
		}
		for i in POOL3 {
			for j in POOL3 {
				for k in POOL3 {
					e := fmt.tprintf("%s(%s, %s, %s)", b, POOL[i].name, POOL[j].name, POOL[k].name)
					expr_case(e, e)
					free_all(context.temp_allocator)
				}
			}
		}
	}
	for op in BINOPS {
		for a in POOL {
			for c in POOL {
				e := fmt.tprintf("%s %s %s", a.name, op, c.name)
				expr_case(e, e)
				free_all(context.temp_allocator)
			}
		}
	}
	// x is a copy of a, modified in place.
	for op in COMPOUND {
		for a in POOL[:VARIABLES] {
			for c in POOL {
				key := fmt.tprintf("%s %s %s", a.name, op, c.name)
				expr_case(key, "x", fmt.tprintf("%s x = %s; x %s %s;", decl_type(a), a.name, op, c.name))
				free_all(context.temp_allocator)
			}
		}
	}
	for op in UNARY {
		for a in POOL {
			e := fmt.tprintf("%s%s", op, a.name)
			expr_case(e, e)
		}
	}
	for a in POOL[:VARIABLES] {
		for op in ([]string{"++", "--"}) {
			expr_case(fmt.tprintf("%s%s", a.name, op), "x", fmt.tprintf("%s x = %s; x%s;", decl_type(a), a.name, op))
			expr_case(fmt.tprintf("%s%s", op, a.name), "x", fmt.tprintf("%s x = %s; %sx;", decl_type(a), a.name, op))
		}
	}
	for t in CTORS {
		for a in POOL {
			e := fmt.tprintf("%s(%s)", t, a.name)
			expr_case(e, e)
		}
		for a in POOL {
			for c in POOL {
				e := fmt.tprintf("%s(%s, %s)", t, a.name, c.name)
				expr_case(e, e)
				free_all(context.temp_allocator)
			}
		}
	}
	for a in POOL {
		for c in POOL {
			e := fmt.tprintf("b1 ? %s : %s", a.name, c.name)
			expr_case(e, e)
			free_all(context.temp_allocator)
		}
	}
}

files :: proc(dir: string) {
	tex2d, tex_arr := golden_make_textures(context.allocator)
	paths := make([dynamic]string)
	for sub in ([]string{"testdata", "demo/media"}) {
		fis, _ := os.read_all_directory_by_path(sub, context.allocator)
		for fi in fis {
			if _, known := oksl.options_of_path(fi.name); known {
				append(&paths, fi.fullpath)
			}
		}
	}
	for path in paths {
		data, _ := os.read_entire_file(path, context.allocator)
		m: ^oksl.Module
		errs: []oksl.Error
		ok: bool
		options, _ := oksl.options_of_path(path)
		m, errs, ok = oksl.compile(string(data), options)
		base := fmt.tprintf("%s/%s", dir, filepath.base(path))
		if !ok {
			_ = os.write_entire_file(fmt.tprintf("%s.errors", base), transmute([]u8)oksl.format_errors(errs))
			continue
		}
		if options.stage == .Compute {
			snapshot_compute(base, m, tex2d, tex_arr)
			oksl.destroy(m)
			free_all(context.temp_allocator)
			continue
		}
		if options.stage == .Vertex {
			oksl.destroy(m)
			continue
		}
		refl := strings.builder_make()
		fmt.sbprintf(&refl, "inputs_used=%v\nchannels_used=%v\nnum_samplers=%d\nchannel_names=%v\nchannel_pos=%v\nblock_size=%d\n", m.inputs_used, m.channels_used, m.num_samplers, m.channel_names, m.channel_pos, m.block_size)
		fmt.sbprintf(&refl, "channel_arrays=%v\npush=%v\n", m.channel_arrays, m.push)
		for un in m.uniforms {
			fmt.sbprintf(&refl, "uniform %v\n", un)
		}
		_ = os.write_entire_file(fmt.tprintf("%s.reflect", base), refl.buf[:])
		_ = os.write_entire_file(fmt.tprintf("%s.spv", base), slice.to_bytes(m.spirv))
		_ = os.write_entire_file(fmt.tprintf("%s.metal", base), transmute([]u8)m.msl)
		W, H :: 96, 54
		push: []u8
		run_opts: oksl.Run_Options
		fp: oksl.Fixed_Push
		if m.push.name == "Oksl_Push" {
			block := slice.to_bytes(make([]u32, (m.block_size + 3) / 4, context.temp_allocator))[:m.block_size]
			oksl.write_builtins(block, {resolution = {W, H, 1}, time = 1.5, frame = 90, frame_rate = 60, mouse = {30, 20, 1, 0}, channel_resolution = {{GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 1}, {GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 1}, {GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 1}, {GOLDEN_TEX_SIZE, GOLDEN_TEX_SIZE, 1}}})
			oksl.set_uniform(m, block, "uSpeed", {0.5})
			oksl.set_uniform(m, block, "uScale", {1.5})
			oksl.set_uniform(m, block, "uTint", {1, 0.9, 0.8})
			oksl.set_uniform(m, block, "uPalette", {1, 0.2, 0.2, 1}, 0)
			oksl.set_uniform(m, block, "uPalette", {0.2, 1, 0.2, 1}, 1)
			oksl.set_uniform(m, block, "uRot", {0.8, 0.6, -0.6, 0.8})
			oksl.set_uniform(m, block, "uMode", {1})
			chans: [oksl.SAMPLER_COUNT]oksl.Channel_Image
			for i in 0 ..< oksl.SAMPLER_COUNT {
				chans[i] = tex_arr if i in m.channel_arrays else tex2d
			}
			push, run_opts = oksl.fixed_push(&fp, m, block, chans[:])
		} else {
			push, run_opts, _, _, _, _ = pack_golden_push(m, tex2d, tex_arr, W, H)
		}
		// Discarded pixels keep this.
		px := make([][4]f32, W * H)
		for &p in px {
			p = {-7, -7, -7, -7}
		}
		scratch: oksl.Scratch
		oksl.run_f32(&m.program, push, W, H, px, &scratch, run_opts)
		oksl.scratch_destroy(&scratch)
		_ = os.write_entire_file(fmt.tprintf("%s.f32", base), slice.to_bytes(px))
		oksl.destroy(m)
		free_all(context.temp_allocator)
	}
}

snapshot_compute :: proc(base: string, m: ^oksl.Module, tex2d, tex_arr: oksl.Channel_Image) {
	refl := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&refl, "threadcount=%v\n", m.threadcount)
	fmt.sbprintf(&refl, "num_samplers=%d\nchannels_used=%v\nchannel_names=%v\nchannel_arrays=%v\nblock_size=%d\n", m.num_samplers, m.channels_used, m.channel_names, m.channel_arrays, m.block_size)
	fmt.sbprintf(&refl, "push=%v\n", m.push)
	for un in m.uniforms {
		fmt.sbprintf(&refl, "uniform %v\n", un)
	}
	_ = os.write_entire_file(fmt.tprintf("%s.reflect", base), refl.buf[:])
	_ = os.write_entire_file(fmt.tprintf("%s.spv", base), slice.to_bytes(m.spirv))
	_ = os.write_entire_file(fmt.tprintf("%s.metal", base), transmute([]u8)m.msl)

	CW, CH :: 32, 16
	push, run_opts, bufs, imgs, ro_bufs, ro_imgs := pack_golden_push(m, tex2d, tex_arr, CW, CH)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_compute(&m.program, push, {4, 4, 2}, &scratch, run_opts)
	bin := make([dynamic]u8, context.temp_allocator)
	for buf, bi in bufs {
		if !ro_bufs[bi] {
			append(&bin, ..slice.to_bytes(buf))
		}
	}
	for im, ii in imgs {
		if !ro_imgs[ii] {
			append(&bin, ..im.data)
		}
	}
	_ = os.write_entire_file(fmt.tprintf("%s.bin", base), bin[:])
}

// ---- compare ----------------------------------------------------------------------------

read_corpus :: proc(dir: string) -> (keys: [dynamic]string, rows: map[string][]string) {
	data, err := os.read_entire_file(fmt.tprintf("%s/corpus.tsv", dir), context.allocator)
	if err != nil {
		fmt.eprintfln("can not read %s/corpus.tsv", dir)
		os.exit(1)
	}
	rows = make(map[string][]string)
	for line in strings.split_lines(string(data)) {
		if line == "" {
			continue
		}
		cols := strings.split(line, "\t")
		append(&keys, cols[0])
		rows[cols[0]] = cols[1:]
	}
	return
}

compare :: proc(ref, dir: string) -> bool {
	same := true
	ref_keys, ref_rows := read_corpus(ref)
	_, rows := read_corpus(dir)
	COUNT :: len(COLUMNS)
	diffs: [COUNT][dynamic]string
	missing := make([dynamic]string)
	for key in ref_keys {
		a := ref_rows[key]
		b, found := rows[key]
		if !found {
			append(&missing, key)
			continue
		}
		if a[0] != b[0] || a[0] == "error" {
			// The outcome, or the diagnostics.
			if !slice.equal(a, b) {
				append(&diffs[0], key)
			}
			continue
		}
		for col in 1 ..< COUNT {
			if a[col] != b[col] {
				append(&diffs[col], key)
			}
		}
	}
	columns := COLUMNS
	fmt.printfln("corpus: %d cases", len(ref_keys))
	for col in 0 ..< COUNT {
		if len(diffs[col]) == 0 {
			continue
		}
		same = false
		fmt.printfln("  %s differs in %d: %s", columns[col], len(diffs[col]), sample(diffs[col][:]))
	}
	if len(missing) > 0 {
		same = false
		fmt.printfln("  missing %d: %s", len(missing), sample(missing[:]))
	}

	fis, _ := os.read_all_directory_by_path(ref, context.allocator)
	by_ext := make(map[string][dynamic]string)
	for fi in fis {
		if fi.name == "corpus.tsv" {
			continue
		}
		a, _ := os.read_entire_file(fi.fullpath, context.allocator)
		b, err := os.read_entire_file(fmt.tprintf("%s/%s", dir, fi.name), context.allocator)
		if err == nil && slice.equal(a, b) {
			continue
		}
		ext := filepath.ext(fi.name)
		list := by_ext[ext]
		append(&list, strings.trim_suffix(fi.name, ext))
		by_ext[ext] = list
	}
	fmt.printfln("files: %d", len(fis) - 1)
	for ext, names in by_ext {
		same = false
		slice.sort(names[:])
		fmt.printfln("  %s differs in %d: %s", ext, len(names), sample(names[:]))
	}
	if same {
		fmt.println("identical")
	}
	return same
}

sample :: proc(keys: []string) -> string {
	N :: 8
	s := strings.join(keys[:min(len(keys), N)], ", ")
	return s if len(keys) <= N else fmt.tprintf("%s, ...", s)
}
