package gpu_parity

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:thread"
import oksl "../.."
import parity "../parity"
import gpu "oplat:gpu"

IMAGE_FORMATS_OPLAT_CS :: `#version 310 es
layout(local_size_x = 8, local_size_y = 4) in;
push ImageFmtPush {
	layout(rgba8) writeonly image2D dst8;
	layout(rgba8) image2D rw8;
	writeonly vec4* oob_out;
} p;
void main() {
	ivec2 sz = imageSize(p.dst8);
	ivec2 q = ivec2(gl_GlobalInvocationID.xy);
	if (q.x >= sz.x || q.y >= sz.y) {
		return;
	}
	vec4 prev = imageLoad(p.rw8, q);
	vec4 oob_load = imageLoad(p.rw8, q + sz);
	imageStore(p.rw8, q + sz, vec4(1.0, 0.0, 0.0, 1.0)); // OOB store must drop
	vec4 next = clamp(prev * 0.5 + vec4(float(q.x) / float(sz.x), float(q.y) / float(sz.y), 0.25, 0.5), vec4(0.0), vec4(1.0));
	imageStore(p.rw8, q, next);
	imageStore(p.dst8, q, vec4(next.b, next.g, next.r, 1.0));
	p.oob_out[q.y * sz.x + q.x] = oob_load;
}`

run_compute_checks :: proc(g: ^Gpu, oplat_dir: string, failed: ^int) -> int {
	infos, err := os.read_all_directory_by_path(oplat_dir, context.allocator)
	if err != nil {
		fmt.printfln("%-20s dir read error  MISMATCH", filepath.base(oplat_dir))
		failed^ += 1
		return 1
	}
	comp_paths := make([dynamic]string)
	for fi in infos {
		if strings.has_suffix(fi.name, ".comp") {
			append(&comp_paths, fi.fullpath)
		}
	}
	slice.sort(comp_paths[:])

	checks := 0
	for path in comp_paths {
		base := filepath.base(path)
		checks += 1
		raw_bytes, rerr := os.read_entire_file(path, context.temp_allocator)
		if rerr != nil {
			fmt.printfln("%-20s read error  MISMATCH", base)
			failed^ += 1
			continue
		}
		detail, ok := compute_oplat_check(g, base, string(raw_bytes), parity.compute_shape(base))
		if !ok {failed^ += 1}
		fmt.printfln("%-20s %s  %s", base, detail, "ok" if ok else "MISMATCH")
		free_all(context.temp_allocator)
	}

	checks += 1
	if_detail, if_ok := compute_oplat_check(g, "image_formats", IMAGE_FORMATS_OPLAT_CS, parity.compute_shape(""))
	if !if_ok {failed^ += 1}
	fmt.printfln("%-20s %s  %s", "image_formats", if_detail, "ok" if if_ok else "MISMATCH")

	return checks
}

oplat_elem_bytes :: proc(m: ^oksl.Module, t: oksl.Type) -> int {
	if t.base == .Struct && t.strukt >= 0 && int(t.strukt) < len(m.structs) {
		return max(m.structs[t.strukt].size, 4)
	}
	if t.base == .Bool || t.base == .Int || t.base == .Uint || t.base == .Float {
		return max(int(t.rows) * max(int(t.cols), 1), 1) * 4
	}
	return 4
}

compute_oplat_check :: proc(g: ^Gpu, name, src: string, shape: parity.Compute_Shape) -> (string, bool) {
	m, errs, ok := oksl.compile(src, {profile = .Glsl, stage = .Compute})
	defer oksl.destroy(m)
	if !ok {
		return strings.trim_space(oksl.format_errors(errs, context.temp_allocator)), false
	}
	cpipe, perr := gpu.compute_pipeline_create(&g.dev, {
		shader     = make_gpu_shader(m),
		group_size = m.threadcount,
	})
	if perr != .None {
		return fmt.tprintf("compute_pipeline_create failed: %v", perr), false
	}
	defer gpu.compute_pipeline_destroy(&g.dev, cpipe)

	rw_w, rw_h := shape.rw_w, shape.rw_h
	ro_w, ro_h := rw_w * 2, rw_h * 2
	y_stride := (ro_w + 7) &~ 7
	tx, ty := int(m.threadcount.x), int(m.threadcount.y)
	extra := 0 if shape.exact_groups else 3
	groups := [3]int{max((rw_w + extra + tx - 1) / tx, 2), max((rw_h + extra + ty - 1) / ty, 2), 3 if m.threadcount.z > 1 else 1}

	push := make([]u8, (m.push.size + 3) &~ 3, context.temp_allocator)
	buf_words := shape.buf_words

	Ptr_Buf :: struct {
		field_idx: int,
		slab:      gpu.Slab,
		ptr:       gpu.Gpu_Ptr,
		nbytes:    int,
		fw:        []bool,
		cpu_w:     []u32,
	}
	Img_Bind :: struct {
		field_idx: int,
		tex:       gpu.Texture,
		w, h:      int,
		nbytes:    int,
		init_d:    []u8,
		cpu_d:     []u8,
	}
	ptrs := make([dynamic]Ptr_Buf, context.temp_allocator)
	imgs := make([dynamic]Img_Bind, context.temp_allocator)
	temp_texs := make([dynamic]gpu.Texture, context.temp_allocator)
	defer {
		for pb in ptrs {gpu.slab_destroy(&g.dev, pb.slab)}
		for im in imgs {gpu.texture_destroy(&g.dev, im.tex)}
		for tx in temp_texs {gpu.texture_destroy(&g.dev, tx)}
	}

	cpu_imgs_table := make([]oksl.Storage_Image, 64, context.temp_allocator)
	spans := make([dynamic]oksl.Gpu_Span, context.temp_allocator)
	has_sampler := false
	up_off := 0

	for f, fi in m.push.fields {
		switch f.kind {
		case .Pointer:
			stride_w := max(oplat_elem_bytes(m, f.type) / 4, 1)
			fw := make([]bool, stride_w, context.temp_allocator)
			if !parity.mark_float_words(m, f.type, 0, fw) {
				return fmt.tprintf("missing struct reflection for %s", f.name), false
			}
			nbytes := buf_words * 4
			sl, serr := gpu.slab_create(&g.dev, .Gpu_Only, nbytes)
			if serr != .None {
				return fmt.tprintf("slab_create failed: %v", serr), false
			}
			ptr := gpu.slab_gpu(&g.dev, sl)
			init_w := make([]u32, buf_words, context.temp_allocator)
			for &w, i in init_w {
				if !fw[i % stride_w] {
					w = 0xdead_0000 | u32((len(ptrs) * 31 + i * 17) & 0xffff)
				} else {
					w = transmute(u32)(f32(((len(ptrs) * 29 + i * 37 + 11) % 64) + 8) * 0.25)
				}
			}
			up_off = (up_off + 15) &~ 15
			assert(up_off + nbytes <= UP_SLAB_SIZE)
			copy(g.up_cpu[up_off:], slice.to_bytes(init_w))
			up_src := gpu.Gpu_Ptr(u64(g.up_ptr) + u64(up_off))
			up_off += nbytes

			gpu.begin(&g.rec)
			gpu.copy_buffer_to_buffer(&g.rec, up_src, ptr, nbytes)
			gpu.barrier(&g.rec, {.Copy}, {.Compute})
			gpu.wait(&g.dev, gpu.submit(&g.rec))

			pv := u64(ptr)
			copy(push[f.offset:f.offset + 8], slice.bytes_from_ptr(&pv, 8))
			cpu_w := slice.clone(init_w, context.temp_allocator)
			append(&spans, oksl.Gpu_Span{base = u64(ptr), bytes = slice.to_bytes(cpu_w)})
			append(&ptrs, Ptr_Buf{fi, sl, ptr, nbytes, fw, cpu_w})

		case .Image:
			tex, terr := gpu.texture_create(&g.dev, {width = u32(rw_w), height = u32(rw_h), format = .RGBA8_Unorm, usage = {.Sampled, .Storage}})
			if terr != .None {
				return fmt.tprintf("storage texture_create failed: %v", terr), false
			}
			nbytes := rw_w * rw_h * 4
			init_d := make([]u8, nbytes, context.temp_allocator)
			for &b, i in init_d {
				b = u8((len(imgs) * 53 + i * 41 + 19) & 255)
			}
			up_off = (up_off + 15) &~ 15
			assert(up_off + nbytes <= UP_SLAB_SIZE)
			copy(g.up_cpu[up_off:], init_d)
			up_src := gpu.Gpu_Ptr(u64(g.up_ptr) + u64(up_off))
			up_off += nbytes

			gpu.begin(&g.rec)
			gpu.texture_init(&g.rec, tex)
			gpu.copy_buffer_to_texture(&g.rec, up_src, tex)
			gpu.barrier(&g.rec, {.Copy}, {.Compute})
			gpu.wait(&g.dev, gpu.submit(&g.rec))

			tv := u32(tex)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&tv, 4))
			cpu_d := slice.clone(init_d, context.temp_allocator)
			slot := int(u32(tex) & 0xFFFF)
			if slot >= len(cpu_imgs_table) {
				return fmt.tprintf("image slot %d out of range", slot), false
			}
			cpu_imgs_table[slot] = {data = cpu_d, width = rw_w, height = rw_h, format = .Rgba8}
			append(&imgs, Img_Bind{fi, tex, rw_w, rw_h, nbytes, init_d, cpu_d})

		case .Texture:
			tex := g.tex[0]
			switch {
			case f.name == "src16":
				tex = g.bound_rgba16f
			case f.name == "src32":
				tex = g.bound_r32f
			case name == "nv12.comp":
				ntex, nerr := gpu.texture_create(&g.dev, {width = u32(ro_w), height = u32(ro_h), format = .RGBA8_Unorm, usage = {.Sampled}})
				if nerr != .None {
					return fmt.tprintf("nv12 source texture_create failed: %v", nerr), false
				}
				append(&temp_texs, ntex)
				src_d := make([]u8, ro_w * ro_h * 4, context.temp_allocator)
				for &b, i in src_d {b = u8((i * 41 + 19) & 255)}
				up_off = (up_off + 15) &~ 15
				copy(g.up_cpu[up_off:], src_d)
				gpu.begin(&g.rec)
				gpu.texture_init(&g.rec, ntex)
				gpu.copy_buffer_to_texture(&g.rec, gpu.Gpu_Ptr(u64(g.up_ptr) + u64(up_off)), ntex)
				gpu.barrier(&g.rec, {.Copy}, {.Compute})
				gpu.wait(&g.dev, gpu.submit(&g.rec))
				up_off += len(src_d)
				tex = ntex
				register_cpu_tex(g, tex, {format = .Rgba8, pixels = src_d, width = ro_w, height = ro_h})
			}
			tv := u32(tex)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&tv, 4))

		case .Sampler:
			has_sampler = true
			sv := u32(g.smp_lin_rep)
			copy(push[f.offset:f.offset + 4], slice.bytes_from_ptr(&sv, 4))

		case .Value:
			write_compute_push_val(push, f.name, f.offset, f.size, rw_w, rw_h, ro_w, ro_h, y_stride)
		}
	}

	gpu.begin(&g.rec)
	gpu.dispatch_bytes(&g.rec, cpipe, push, u32(groups.x), u32(groups.y), u32(groups.z))
	gpu.barrier(&g.rec, {.Compute}, {.Copy})
	down_off := 0
	for pb in ptrs {
		down_off = (down_off + 15) &~ 15
		assert(down_off + pb.nbytes <= DOWN_SLAB_SIZE)
		gpu.copy_buffer_to_buffer(&g.rec, pb.ptr, gpu.Gpu_Ptr(u64(g.down_ptr) + u64(down_off)), pb.nbytes)
		down_off += pb.nbytes
	}
	for im in imgs {
		down_off = (down_off + 15) &~ 15
		assert(down_off + im.nbytes <= DOWN_SLAB_SIZE)
		gpu.copy_texture_to_buffer(&g.rec, im.tex, gpu.Gpu_Ptr(u64(g.down_ptr) + u64(down_off)))
		down_off += im.nbytes
	}
	gpu.barrier(&g.rec, {.Copy}, {.Host})
	gpu.wait(&g.dev, gpu.submit(&g.rec))

	// Run CPU compute across 3 threads matching parity.compute_cpu.
	Compute_Job :: struct {
		prog:  ^oksl.Program,
		push:  []u8,
		grp:   [3]int,
		opts:  oksl.Run_Options,
		first: int,
		count: int,
	}
	opts := oksl.Run_Options{
		spans    = spans[:],
		textures = g.cpu_texs[:],
		samplers = oksl.OPLAT_SAMPLERS[:],
		images   = cpu_imgs_table,
	}
	total := groups.x * groups.y * groups.z
	third := total / 3
	jobs := [3]Compute_Job{
		{&m.program, push, groups, opts, 0, third},
		{&m.program, push, groups, opts, third, third},
		{&m.program, push, groups, opts, third * 2, -1},
	}
	threads: [3]^thread.Thread
	for &th, ti in threads {
		th = thread.create_and_start_with_poly_data(&jobs[ti], proc(job: ^Compute_Job) {
			s: oksl.Scratch
			defer oksl.scratch_destroy(&s)
			oksl.run_compute(job.prog, job.push, job.grp, &s, job.opts, job.first, job.count)
		})
	}
	for th in threads {thread.destroy(th)}

	// Compare readback data against CPU.
	max_f_err: f32 = 0
	mismatches := 0
	float_tol := max(f32(1e-4), sampling_tolerance(g.limits, .Rgba8, .Linear, true, 1.0, 1.0)) if has_sampler else f32(1e-4)
	off := 0
	for pb, pi in ptrs {
		off = (off + 15) &~ 15
		gw := slice.reinterpret([]u32, g.down_cpu[off:off + pb.nbytes])
		cw := pb.cpu_w
		off += pb.nbytes
		for k in 0 ..< len(cw) {
			if gw[k] == cw[k] {continue}
			if !pb.fw[k % len(pb.fw)] {
				if mismatches < 4 {
					fmt.printfln("  buffer %d [%d]: gpu 0x%08x, cpu 0x%08x", pi, k, gw[k], cw[k])
				}
				mismatches += 1
				continue
			}
			gf, cf := transmute(f32)gw[k], transmute(f32)cw[k]
			if parity.same_float(gf, cf) {continue}
			d := abs(gf - cf)
			max_f_err = max(max_f_err, d)
			if !(d <= float_tol) {
				if mismatches < 4 {
					fmt.printfln("  buffer %d [%d]: gpu %v (0x%08x), cpu %v (0x%08x)", pi, k, gf, gw[k], cf, cw[k])
				}
				mismatches += 1
			}
		}
	}
	for im, ii in imgs {
		off = (off + 15) &~ 15
		gb := g.down_cpu[off:off + im.nbytes]
		cb := im.cpu_d
		off += im.nbytes
		for k in 0 ..< len(gb) {
			d := abs(int(gb[k]) - int(cb[k]))
			max_f_err = max(max_f_err, f32(d) / 255.0)
			if d > 1 {
				if mismatches < 4 {
					fmt.printfln("  image %d [%d]: gpu %d, cpu %d", ii, k, gb[k], cb[k])
				}
				mismatches += 1
			}
		}
	}
	return fmt.tprintf("max float err %.6f, mismatches %d", max_f_err, mismatches), mismatches == 0
}

write_compute_push_val :: proc(push: []u8, name: string, offset, size, rw_w, rw_h, ro_w, ro_h, y_stride: int) {
	dst := push[offset:offset + size]
	switch name {
	case "uDt":
		v := f32(0.25)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uScale":
		v := f32(1.25)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uCount":
		v := u32(500)
		copy(dst, slice.bytes_from_ptr(&v, 4))
	case "uMatArr0":
		v := [4]f32{1, 2, 3, 4}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "uMatArr1":
		v := [4]f32{5, 6, 7, 8}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "ky":
		v := [4]i32{13933, 46871, 4732, 1081344}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "ku":
		v := [4]i32{-7509, -25259, 32768, 33685504}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "kv":
		v := [4]i32{32768, -29763, -3005, 255}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	case "size":
		if size == 16 {
			v := [4]u32{u32(ro_w), u32(ro_h), u32(y_stride), u32(y_stride * ro_h)}
			copy(dst, slice.bytes_from_ptr(&v, 16))
		} else if size == 8 {
			v := [2]u32{u32(rw_w), u32(rw_h)}
			copy(dst, slice.bytes_from_ptr(&v, 8))
		}
	case "tint":
		v := [4]f32{0.9, 0.7, 0.4, 1.0}
		copy(dst, slice.bytes_from_ptr(&v, 16))
	}
}
