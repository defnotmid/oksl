#+build darwin
// Compiles oksl's Layout.Oplat MSL 3.0 shaders with Metal's runtime compiler
// (checking every static_assert(sizeof / alignof / __builtin_offsetof)) and
// draws one full-screen triangle coloured from setVertexBytes / setFragmentBytes
// at buffer 0, comparing the pixels against oksl's CPU VM.
//
//     odin run tools/metal_push
package metal_push

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import NS "core:sys/darwin/Foundation"
import MTL "vendor:darwin/Metal"
import oksl "../.."

Push_Draw :: struct {
	view_proj: matrix[4, 4]f32,
	tint:      [4]f32,
	count:     u32,
}

#assert(size_of(Push_Draw) == 96)
#assert(align_of(Push_Draw) == 16)
#assert(offset_of(Push_Draw, view_proj) == 0)
#assert(offset_of(Push_Draw, tint) == 64)
#assert(offset_of(Push_Draw, count) == 80)

VS_SRC :: `#version 300 es
push Push_Draw {
	mat4 view_proj;
	vec4 tint;
	uint count;
} draw;
layout(location = 0) out vec4 v_color;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	gl_Position = draw.view_proj * vec4(pos, 0.0, 1.0);
	v_color = draw.tint * float(draw.count) * 0.25;
}
`

FS_SRC :: `#version 300 es
precision highp float;
push Push_Draw {
	mat4 view_proj;
	vec4 tint;
	uint count;
} draw;
layout(location = 0) in vec4 v_color;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = v_color;
}
`

All_Types_Inner :: struct {
	a: [2]f32,
	b: f32,
}

All_Types_Push :: struct {
	v3:  [3]f32,
	m2:  matrix[2, 2]f32,
	iv:  [2]i32,
	uv:  [3]u32,
	v4:  [4]f32,
	m3:  matrix[3, 3]f32,
	arr: [2]All_Types_Inner,
}

#assert(size_of(All_Types_Inner) == 12)
#assert(align_of(All_Types_Inner) == 4)
#assert(offset_of(All_Types_Inner, a) == 0)
#assert(offset_of(All_Types_Inner, b) == 8)
#assert(size_of(All_Types_Push) == 128)
#assert(align_of(All_Types_Push) == 8)
#assert(offset_of(All_Types_Push, v3) == 0)
#assert(offset_of(All_Types_Push, m2) == 16)
#assert(offset_of(All_Types_Push, iv) == 32)
#assert(offset_of(All_Types_Push, uv) == 40)
#assert(offset_of(All_Types_Push, v4) == 52)
#assert(offset_of(All_Types_Push, m3) == 68)
#assert(offset_of(All_Types_Push, arr) == 104)

ALL_TYPES_FS :: `#version 300 es
precision highp float;
struct All_Types_Inner {
	vec2 a;
	float b;
};
push All_Types_Push {
	vec3 v3;
	mat2 m2;
	ivec2 iv;
	uvec3 uv;
	vec4 v4;
	mat3 m3;
	All_Types_Inner arr[2];
} p;
layout(location = 0) out vec4 out_color;
void main() {
	int idx = int(gl_FragCoord.x) & 1;
	int band = int(gl_FragCoord.y) & 3;
	All_Types_Inner item = p.arr[idx];
	if (band == 0) {
		out_color = vec4(p.m3 * vec3(1.0, 0.0, 0.0) + vec3(item.a.x * 0.25, 0.0, 0.0), 1.0);
	} else if (band == 1) {
		out_color = vec4(p.m3 * vec3(0.0, 1.0, 0.0) + vec3(0.0, item.a.y * 0.25, 0.0), 1.0);
	} else if (band == 2) {
		out_color = vec4(p.m3 * vec3(0.0, 0.0, 1.0) + vec3(0.0, 0.0, item.b * 0.25), 1.0);
	} else {
		vec2 q = p.m2 * p.v3.xy;
		float f0 = clamp(q.x + float(p.iv.x) * 0.05 + p.v4.w * 0.2, 0.0, 1.0);
		float f1 = clamp(q.y + float(p.iv.y) * 0.05 + p.v3.z * 0.2 + float(p.uv.x) * 0.05, 0.0, 1.0);
		float f2 = clamp(p.v4.x + p.v4.y * 0.25 + float(p.uv.y + p.uv.z) * 0.04 + item.b * 0.2, 0.0, 1.0);
		out_color = vec4(f0, f1, f2, 1.0);
	}
}
`

Push_Discard :: struct {
	iters: i32,
	seed:  f32,
}

#assert(size_of(Push_Discard) == 8)
#assert(align_of(Push_Discard) == 4)
#assert(offset_of(Push_Discard, iters) == 0)
#assert(offset_of(Push_Discard, seed) == 4)

DISCARD_TERM_FS :: `#version 300 es
precision highp float;
push Push_Discard {
	int iters;
	float seed;
} u;
layout(location = 0) out vec4 out_color;
void maybe_discard(int i) {
	if (i == 0 && u.seed > -10.0 && gl_FragCoord.x >= 0.0) {
		discard;
	}
}
void main() {
	float acc = u.seed;
	for (int i = 0; i < u.iters; i++) {
		maybe_discard(i);
		acc = fract(acc * 1.000001 + float(i) * 1e-7 + u.seed);
	}
	out_color = vec4(acc, 1.0 - acc, 0.0, 1.0);
}
`

compile_msl_lib :: proc(device: ^MTL.Device, label: string, msl_src: string) -> (lib: ^MTL.Library, ok: bool) {
	opts := MTL.new(MTL.CompileOptions)
	defer opts->release()
	opts->setLanguageVersion(._3_0)
	src_ns := NS.to_ns_string(msl_src)
	defer src_ns->release()
	err: ^NS.Error
	lib, err = device->newLibraryWithSource(src_ns, opts)
	if lib == nil {
		msg := NS.to_odin_string(err->localizedDescription(), context.temp_allocator) if err != nil else "unknown Metal error"
		fmt.eprintfln("%s: Metal 3.0 compilation failed: %s", label, msg)
		return nil, false
	}
	return lib, true
}

render_and_check_triangle :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue, p: ^oksl.Pipeline, push_bytes: []u8) -> bool {
	vlib, vok := compile_msl_lib(device, "triangle.vert", p.vertex.msl)
	if !vok {
		return false
	}
	defer vlib->release()
	flib, fok := compile_msl_lib(device, "triangle.frag", p.fragment.msl)
	if !fok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		fmt.eprintln("triangle: missing oksl_main in Metal library")
		return false
	}
	defer vfn->release()
	defer ffn->release()

	W :: 16
	H :: 16
	td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	td->setUsage({.RenderTarget})
	td->setStorageMode(.Shared)
	tex := device->newTextureWithDescriptor(td)
	if tex == nil {
		fmt.eprintln("triangle: failed to create render target texture")
		return false
	}
	defer tex->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("triangle: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(tex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->setVertexBytes(push_bytes, 0)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	tex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	// Reference on CPU VM.
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	pos := make([][4]f32, 3)
	defer delete(pos)
	varys := make([]f32, 3 * p.vertex.varying_floats)
	defer delete(varys)
	oksl.run_vertex(&p.vertex.program, push_bytes, nil, 3, pos, varys, &scratch)

	// Constant tint across full-screen triangle: check all pixels against vertex 0's varying.
	v0 := [4]f32{varys[0], varys[1], varys[2], varys[3]}
	fvar := []oksl.Varying{{a = v0}}
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&p.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {varyings = fvar})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		d := abs(int(gpu_px[i]) - int(cpu_px[i]))
		max_diff = max(max_diff, d)
	}
	fmt.printfln("triangle parity: max channel diff = %d (expected <= 1)", max_diff)
	return max_diff <= 1
}

render_and_check_all_types :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue, m: ^oksl.Module, push_bytes: []u8) -> bool {
	lib, ok := compile_msl_lib(device, "all_types.frag", m.msl)
	if !ok {
		return false
	}
	defer lib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	ffn := lib->newFunctionWithName(entry_ns)
	vs := `#version 300 es
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "all_types.vert", vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		fmt.eprintln("all_types: missing oksl_main in Metal library")
		return false
	}
	defer vfn->release()
	defer ffn->release()

	W :: 8
	H :: 8
	td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	td->setUsage({.RenderTarget})
	td->setStorageMode(.Shared)
	tex := device->newTextureWithDescriptor(td)
	if tex == nil {
		fmt.eprintln("all_types: failed to create render target texture")
		return false
	}
	defer tex->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("all_types: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(tex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	tex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&m.program, push_bytes, W, H, cpu_px, W * 4, &scratch)

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		d := abs(int(gpu_px[i]) - int(cpu_px[i]))
		max_diff = max(max_diff, d)
	}
	fmt.printfln("all_types parity: max channel diff = %d (expected <= 1)", max_diff)
	return max_diff <= 1
}

render_and_check_discard_terminate :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue, m: ^oksl.Module) -> bool {
	if !strings.contains(m.msl, "bool _discarded;") ||
	   !strings.contains(m.msl, "discard_fragment();") ||
	   !strings.contains(m.msl, "g._discarded = true;") ||
	   !strings.contains(m.msl, "if (g._discarded) return;") ||
	   !strings.contains(m.msl, "if (g._discarded) return Oksl_Out{};") {
		fmt.eprintfln("discard_term: missing early-return discard guards in MSL:\n%s", m.msl)
		return false
	}

	lib, ok := compile_msl_lib(device, "discard_term.frag", m.msl)
	if !ok {
		return false
	}
	defer lib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	ffn := lib->newFunctionWithName(entry_ns)
	vs := `#version 300 es
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "discard_term.vert", vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	defer vfn->release()
	defer ffn->release()

	W :: 16
	H :: 16
	td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	td->setUsage({.RenderTarget})
	td->setStorageMode(.Shared)
	tex := device->newTextureWithDescriptor(td)
	defer tex->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	pd := Push_Discard{iters = 16_000_000, seed = 0.12345}
	push_bytes := slice.bytes_from_ptr(&pd, size_of(pd))
	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(tex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0.2, 0.4, 0.6, 1.0})

	start := time.now()
	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()
	elapsed := time.since(start)

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	tex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	// Every pixel discarded on iteration 0: texture must keep the clear colour (51, 102, 153, 255).
	want_clear := [4]u8{51, 102, 153, 255}
	for p in 0 ..< W * H {
		for c in 0 ..< 4 {
			if abs(int(gpu_px[p * 4 + c]) - int(want_clear[c])) > 2 {
				fmt.eprintfln("discard_term: pixel %d ch %d expected clear %d, got %d", p, c, want_clear[c], gpu_px[p * 4 + c])
				return false
			}
		}
	}
	ms := f64(time.duration_nanoseconds(elapsed)) / 1e6
	if elapsed > 500 * time.Millisecond {
		fmt.eprintfln("discard_term: 16M-iter loop kept running after discard (%.2f ms)", ms)
		return false
	}
	fmt.printfln("discard_term: Metal 3.0 discard exits caller loop immediately (%.2f ms): ok", ms)
	return true
}

main :: proc() {
	device := MTL.CreateSystemDefaultDevice()
	if device == nil {
		fmt.eprintln("no Metal device")
		os.exit(1)
	}
	defer device->release()
	queue := device->newCommandQueue()
	defer queue->release()

	p, errs, ok := oksl.compile_pipeline({vertex = VS_SRC, fragment = FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		os.exit(1)
	}
	draw := Push_Draw {
		view_proj = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		tint  = {0.2, 0.4, 0.1, 0.25},
		count = 2,
	}
	if !render_and_check_triangle(device, queue, p, slice.bytes_from_ptr(&draw, size_of(draw))) {
		os.exit(1)
	}

	am, aerrs, aok := oksl.compile(ALL_TYPES_FS, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(am)
	if !aok {
		fmt.eprint(oksl.format_errors(aerrs))
		os.exit(1)
	}
	all_types := All_Types_Push {
		v3 = {0.35, 0.25, 0.45},
		m2 = matrix[2, 2]f32{
			0.8, 0.4,
			0.3, 0.9,
		},
		iv = {2, 3},
		uv = {1, 2, 3},
		v4 = {0.15, 0.35, 0.2, 0.5},
		m3 = matrix[3, 3]f32{
			0.12, 0.45, 0.78,
			0.23, 0.56, 0.89,
			0.34, 0.67, 0.91,
		},
		arr = {
			{a = {0.2, 0.6}, b = 0.4},
			{a = {0.7, 0.1}, b = 0.8},
		},
	}
	if !render_and_check_all_types(device, queue, am, slice.bytes_from_ptr(&all_types, size_of(all_types))) {
		os.exit(1)
	}
	fmt.println("all_types.frag: Metal 3.0 render parity & static_asserts ok")

	dm, derrs, dok := oksl.compile(DISCARD_TERM_FS, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(dm)
	if !dok {
		fmt.eprint(oksl.format_errors(derrs))
		os.exit(1)
	}
	if !render_and_check_discard_terminate(device, queue, dm) {
		os.exit(1)
	}
	if !render_and_check_indexed_depth(device, queue) {
		os.exit(1)
	}
	if !render_and_check_fixed_rule(device, queue) {
		os.exit(1)
	}
	if !render_and_check_fixed_rule_bool_and_matrices(device, queue) {
		os.exit(1)
	}
	if !render_and_check_textured_quad(device, queue) {
		os.exit(1)
	}
	if !render_and_check_texture_array(device, queue) {
		os.exit(1)
	}
	if !render_and_check_shadertoy_tex(device, queue) {
		os.exit(1)
	}
	if !render_and_check_fixed_rule_glsl(device, queue) {
		os.exit(1)
	}
	if !render_and_check_fixed_rule_sksl(device, queue) {
		os.exit(1)
	}
	if !render_and_check_compute_storage_and_hist(device, queue) {
		os.exit(1)
	}
	if !render_and_check_compute_nv12(device, queue) {
		os.exit(1)
	}
	if !render_and_check_pointee_matrices(device, queue) {
		os.exit(1)
	}
	if !render_and_check_pointee_handles(device, queue) {
		os.exit(1)
	}
	if !render_and_check_pointee_handle_arrays(device, queue) {
		os.exit(1)
	}
	if !render_and_check_ptr_neg_index(device, queue) {
		os.exit(1)
	}
	if !render_and_check_inlined_pointee_handle(device, queue) {
		os.exit(1)
	}
	if !render_and_check_compute_storage_rgba16f(device, queue) {
		os.exit(1)
	}
	fmt.println("metal_push: all checks passed")
}

Vertex_R2 :: struct {
	pos: [3]f32,
	uv:  [2]f32,
}

#assert(size_of(Vertex_R2) == 20)
#assert(align_of(Vertex_R2) == 4)
#assert(offset_of(Vertex_R2, pos) == 0)
#assert(offset_of(Vertex_R2, uv) == 12)

Draw_R2 :: struct {
	view_proj: matrix[4, 4]f32,
	verts:     u64,
	tint:      [4]f32,
}

#assert(size_of(Draw_R2) == 96)
#assert(align_of(Draw_R2) == 16)
#assert(offset_of(Draw_R2, view_proj) == 0)
#assert(offset_of(Draw_R2, verts) == 64)
#assert(offset_of(Draw_R2, tint) == 72)

R2_VS_SRC :: `#version 300 es
struct Vertex { vec3 pos; vec2 uv; };
push Draw { mat4 view_proj; readonly Vertex* verts; vec4 tint; } draw;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = draw.verts[gl_VertexID];
	gl_Position = draw.view_proj * vec4(v.pos, 1.0);
	v_uv = v.uv;
}
`

R2_FS_SRC :: `#version 300 es
precision highp float;
struct Vertex { vec3 pos; vec2 uv; };
push Draw { mat4 view_proj; readonly Vertex* verts; vec4 tint; } draw;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = vec4(v_uv.x * draw.tint.x, v_uv.y * draw.tint.y, draw.tint.z, draw.tint.w);
}
`

render_and_check_indexed_depth :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	p, errs, ok := oksl.compile_pipeline({vertex = R2_VS_SRC, fragment = R2_FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	vlib, vok := compile_msl_lib(device, "r2_draw.vert", p.vertex.msl)
	if !vok {
		return false
	}
	defer vlib->release()
	flib, fok := compile_msl_lib(device, "r2_draw.frag", p.fragment.msl)
	if !fok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		fmt.eprintln("r2_draw: missing oksl_main in Metal library")
		return false
	}
	defer vfn->release()
	defer ffn->release()

	// Two overlapping axis-aligned quads: quad 0 covers left half at z=0.25, quad 1 covers full screen at z=0.75.
	verts := [8]Vertex_R2{
		// Quad 0 (x in [-1, 0], y in [-1, 1], z = 0.25)
		{pos = {-1, -1, 0.25}, uv = {0.9, 0.2}},
		{pos = {0, -1, 0.25}, uv = {0.9, 0.2}},
		{pos = {0, 1, 0.25}, uv = {0.9, 0.2}},
		{pos = {-1, 1, 0.25}, uv = {0.9, 0.2}},
		// Quad 1 (x in [-1, 1], y in [-1, 1], z = 0.75)
		{pos = {-1, -1, 0.75}, uv = {0.2, 0.85}},
		{pos = {1, -1, 0.75}, uv = {0.2, 0.85}},
		{pos = {1, 1, 0.75}, uv = {0.2, 0.85}},
		{pos = {-1, 1, 0.75}, uv = {0.2, 0.85}},
	}
	// Drawn back-to-front so depth testing decides the left half (z=0.25 beats z=0.75).
	indices := [12]u16{
		4, 5, 6, 4, 6, 7,
		0, 1, 2, 0, 2, 3,
	}
	vb := device->newBufferWithBytes(slice.bytes_from_ptr(raw_data(verts[:]), size_of(verts)), {})
	ib := device->newBufferWithBytes(slice.bytes_from_ptr(raw_data(indices[:]), size_of(indices)), {})
	if vb == nil || ib == nil {
		fmt.eprintln("r2_draw: failed to create Metal buffers")
		return false
	}
	defer vb->release()
	defer ib->release()

	W :: 16
	H :: 16
	ctd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	ctd->setUsage({.RenderTarget})
	ctd->setStorageMode(.Shared)
	ctex := device->newTextureWithDescriptor(ctd)
	dtd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.Depth32Float, W, H, false)
	dtd->setUsage({.RenderTarget})
	dtd->setStorageMode(.Private)
	dtex := device->newTextureWithDescriptor(dtd)
	if ctex == nil || dtex == nil {
		fmt.eprintln("r2_draw: failed to create textures")
		return false
	}
	defer ctex->release()
	defer dtex->release()

	dsd := MTL.new(MTL.DepthStencilDescriptor)
	defer dsd->release()
	dsd->setDepthCompareFunction(.Less)
	dsd->setDepthWriteEnabled(true)
	dss := device->newDepthStencilStateWithDescriptor(dsd)
	if dss == nil {
		fmt.eprintln("r2_draw: failed to create depth stencil state")
		return false
	}
	defer dss->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	rpd->setDepthAttachmentPixelFormat(.Depth32Float)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("r2_draw: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(ctex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})
	da := pass->depthAttachment()
	da->setTexture(dtex)
	da->setLoadAction(.Clear)
	da->setStoreAction(.DontCare)
	da->setClearDepth(1.0)

	gpu_addr := u64(vb->gpuAddress())
	draw := Draw_R2{
		view_proj = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		verts = gpu_addr,
		tint  = {0.8, 0.9, 0.5, 1.0},
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(draw))

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->setDepthStencilState(dss)
	enc->useResource(cast(^MTL.Resource)vb, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawIndexedPrimitives(.Triangle, len(indices), .UInt16, ib, 0)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	ctex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	// Reference on CPU VM: pull every indexed vertex and rasterize with depth < compare.
	v_bytes := slice.bytes_from_ptr(raw_data(verts[:]), size_of(verts))
	spans := []oksl.Gpu_Span{{base = gpu_addr, bytes = v_bytes}}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	vert_pos := make([][4]f32, len(verts))
	defer delete(vert_pos)
	vert_var := make([]f32, len(verts) * p.vertex.varying_floats)
	defer delete(vert_var)
	for vtx in 0 ..< len(verts) {
		vp: [1][4]f32
		vv := make([]f32, p.vertex.varying_floats)
		defer delete(vv)
		oksl.run_vertex(&p.vertex.program, push_bytes, nil, 1, vp[:], vv, &scratch, {first_vertex = vtx, spans = spans})
		vert_pos[vtx] = vp[0]
		copy(vert_var[vtx * p.vertex.varying_floats:], vv)
	}

	cpu_px := make([][4]f32, W * H)
	cpu_depth := make([]f32, W * H)
	defer delete(cpu_px)
	defer delete(cpu_depth)
	for i in 0 ..< W * H {
		cpu_depth[i] = 1.0
	}
	for t := 0; t < len(indices); t += 3 {
		i0, i1, i2 := indices[t], indices[t + 1], indices[t + 2]
		z := vert_pos[i0].z
		v0 := [4]f32{vert_var[int(i0) * 2 + 0], vert_var[int(i0) * 2 + 1], 0, 0}
		xmin := min(vert_pos[i0].x, min(vert_pos[i1].x, vert_pos[i2].x))
		xmax := max(vert_pos[i0].x, max(vert_pos[i1].x, vert_pos[i2].x))
		for py in 0 ..< H {
			for px in 0 ..< W {
				ndcx := (f32(px) + 0.5) / f32(W) * 2.0 - 1.0
				if ndcx >= xmin && ndcx <= xmax && z < cpu_depth[py * W + px] {
					q_out: [4][4]f32
					q_sh: [1]oksl.Quad_Lanes
					q_orig := [1][2]i32{{i32(px), i32(py)}}
					v_rec := [8]f32{v0.x, v0.x, v0.x, v0.x, v0.y, v0.y, v0.y, v0.y}
					tgts := [1][][4]f32{q_out[:]}
					oksl.run_fragment(&p.fragment.program, push_bytes, {count = 1, origin = q_orig[:], varyings = v_rec[:]}, tgts[:], q_sh[:], &scratch, {spans = spans})
					cpu_px[py * W + px] = q_out[0]
					cpu_depth[py * W + px] = z
				}
			}
		}
	}

	max_diff := 0
	for i in 0 ..< W * H {
		for ch in 0 ..< 4 {
			cb := u8(clamp(int(cpu_px[i][ch] * 255.0 + 0.5), 0, 255))
			max_diff = max(max_diff, abs(int(gpu_px[i * 4 + ch]) - int(cb)))
		}
	}
	fmt.printfln("r2 indexed depth parity: max channel diff = %d (expected <= 1)", max_diff)
	return max_diff <= 1
}

render_and_check_fixed_rule :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}
`
	fs_src := `uniform float uScale;
uniform vec2 uShift;
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = (p + uShift) / iResolution.xy;
	c = vec4(uv.x * uScale, uv.y, iTime * 0.25, 1.0);
}
`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "fixed_rule.vert", vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "fixed_rule.frag", fm.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		fmt.eprintln("fixed_rule: missing oksl_main")
		return false
	}
	defer vfn->release()
	defer ffn->release()

	W :: 16
	H :: 16
	td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	td->setUsage({.RenderTarget})
	td->setStorageMode(.Shared)
	tex := device->newTextureWithDescriptor(td)
	if tex == nil {
		fmt.eprintln("fixed_rule: failed to create texture")
		return false
	}
	defer tex->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("fixed_rule: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, time = 2.0})
	oksl.set_uniform(fm, rec, "uScale", {0.75})
	oksl.set_uniform(fm, rec, "uShift", {1.5, 2.5})

	ub := device->newBufferWithBytes(rec, {})
	if ub == nil {
		fmt.eprintln("fixed_rule: failed to create uniform buffer")
		return false
	}
	defer ub->release()
	gpu_addr := u64(ub->gpuAddress())
	st_push := [5]u64{gpu_addr, 0, 0, 0, 0}
	push_bytes := slice.bytes_from_ptr(&st_push[0], fm.push.size)

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(tex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)ub, {.Read})
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	tex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = gpu_addr, bytes = rec}}})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("r2 fixed_rule parity: max channel diff = %d (expected <= 1)", max_diff)
	return max_diff <= 1
}

Metal_Tables :: struct {
	tex2d:          u64,
	tex2d_array:    u64,
	itex2d:         u64,
	utex2d:         u64,
	img2d_w:        u64,
	img2d_rw:       u64,
	img2d_array_w:  u64,
	img2d_array_rw: u64,
	uimg2d_rw:      u64,
	iimg2d_rw:      u64,
}

#assert(size_of(Metal_Tables) == 80)
#assert(offset_of(Metal_Tables, tex2d) == 0)
#assert(offset_of(Metal_Tables, tex2d_array) == 8)

make_metal_sampler :: proc(device: ^MTL.Device, s: oksl.Gpu_Sampler) -> ^MTL.SamplerState {
	sd := MTL.new(MTL.SamplerDescriptor)
	defer sd->release()
	f: MTL.SamplerMinMagFilter = .Linear if s.filter == .Linear else .Nearest
	sd->setMinFilter(f)
	sd->setMagFilter(f)
	sd->setMipFilter(.Linear)
	sd->setSAddressMode(.Repeat if s.wrap[0] == .Repeat else .ClampToEdge)
	sd->setTAddressMode(.Repeat if s.wrap[1] == .Repeat else .ClampToEdge)
	sd->setSupportArgumentBuffers(true)
	return device->newSamplerStateWithDescriptor(sd)
}

make_oplat_samplers :: proc(device: ^MTL.Device) -> (^MTL.Buffer, [8]^MTL.SamplerState) {
	states: [8]^MTL.SamplerState
	ids: [8]MTL.ResourceID
	for s, i in oksl.OPLAT_SAMPLERS {
		states[i] = make_metal_sampler(device, s)
		ids[i] = states[i]->gpuResourceID()
	}
	buf := device->newBufferWithBytes(slice.bytes_from_ptr(&ids[0], size_of(ids)), {})
	return buf, states
}

destroy_oplat_samplers :: proc(buf: ^MTL.Buffer, states: [8]^MTL.SamplerState) {
	if buf != nil {
		buf->release()
	}
	for s in states {
		if s != nil {
			s->release()
		}
	}
}

make_metal_tables :: proc(device: ^MTL.Device, id_buf: ^MTL.Buffer) -> ^MTL.Buffer {
	addr := u64(id_buf->gpuAddress())
	tables := Metal_Tables{
		tex2d          = addr,
		tex2d_array    = addr,
		itex2d         = addr,
		utex2d         = addr,
		img2d_w        = addr,
		img2d_rw       = addr,
		img2d_array_w  = addr,
		img2d_array_rw = addr,
		uimg2d_rw      = addr,
		iimg2d_rw      = addr,
	}
	return device->newBufferWithBytes(slice.bytes_from_ptr(&tables, size_of(tables)), {})
}

upload_metal_tex :: proc(device: ^MTL.Device, im: oksl.Channel_Image) -> ^MTL.Texture {
	layers := max(im.layers, 1)
	td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, NS.UInteger(im.width), NS.UInteger(im.height), false)
	if layers > 1 || im.layers > 0 {
		td->setTextureType(._2DArray)
		td->setArrayLength(NS.UInteger(layers))
	}
	n_levels := 1 + len(im.levels)
	td->setMipmapLevelCount(NS.UInteger(n_levels))
	td->setUsage({.ShaderRead})
	td->setStorageMode(.Shared)
	tex := device->newTextureWithDescriptor(td)
	if tex == nil {
		return nil
	}
	row_stride := im.stride if im.stride != 0 else im.width * 4
	layer_stride := im.layer_stride if im.layer_stride != 0 else row_stride * im.height
	for layer in 0 ..< layers {
		ptr := &im.pixels[layer * layer_stride]
		tex->replaceRegion(MTL.Region{origin = {0, 0, 0}, size = {NS.UInteger(im.width), NS.UInteger(im.height), 1}}, 0, NS.UInteger(layer), ptr, NS.UInteger(row_stride), NS.UInteger(layer_stride))
	}
	for lv, i in im.levels {
		lv_stride := lv.stride if lv.stride != 0 else lv.width * 4
		lv_lstride := lv.layer_stride if lv.layer_stride != 0 else lv_stride * lv.height
		for layer in 0 ..< layers {
			ptr := &lv.texels[layer * lv_lstride]
			tex->replaceRegion(MTL.Region{origin = {0, 0, 0}, size = {NS.UInteger(lv.width), NS.UInteger(lv.height), 1}}, NS.UInteger(i + 1), NS.UInteger(layer), ptr, NS.UInteger(lv_stride), NS.UInteger(lv_lstride))
		}
	}
	return tex
}

render_and_check_textured_quad :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src := `#version 300 es
struct Vertex { vec3 pos; vec2 uv; };
push Quad {
	readonly Vertex* verts;
	texture2D tex;
	sampler smp_lin;
	sampler smp_near;
	float lod;
} d;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = d.verts[gl_VertexID];
	gl_Position = vec4(v.pos, 1.0);
	v_uv = v.uv;
}`
	fs_src := `#version 300 es
precision highp float;
struct Vertex { vec3 pos; vec2 uv; };
push Quad {
	readonly Vertex* verts;
	texture2D tex;
	sampler smp_lin;
	sampler smp_near;
	float lod;
} d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
vec4 helper(texture2D t, sampler s, vec2 uv, float lod) {
	return textureLod(t, s, uv, lod);
}
void main() {
	vec4 a = texture(d.tex, d.smp_lin, v_uv);
	vec4 b = helper(d.tex, d.smp_near, v_uv * 1.5, d.lod);
	fragColor = 0.5 * (a + b);
}`
	pipe, perrs, pok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pipe)
	if !pok {
		fmt.eprint(oksl.format_errors(perrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "r3_texquad.vert", pipe.vertex.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "r3_texquad.frag", pipe.fragment.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 16, 16
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8((x * 17 + y * 5) & 0xFF)
			src_px[i + 1] = u8((y * 19 + 40) & 0xFF)
			src_px[i + 2] = u8(((TW - x) * 13 + y * 7) & 0xFF)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{
		format = .Rgba8,
		pixels = src_px,
		width  = TW,
		height = TH,
		stride = TW * 4,
		levels = levels[:n_levels - 1],
	}
	oksl.channel_build_levels(img)

	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	verts := [6]Vertex_R2{
		{pos = {-1,  1, 0}, uv = {0, 0}},
		{pos = { 1,  1, 0}, uv = {1, 0}},
		{pos = {-1, -1, 0}, uv = {0, 1}},
		{pos = { 1,  1, 0}, uv = {1, 0}},
		{pos = { 1, -1, 0}, uv = {1, 1}},
		{pos = {-1, -1, 0}, uv = {0, 1}},
	}
	verts_bytes := slice.bytes_from_ptr(&verts[0], size_of(verts))
	vb := device->newBufferWithBytes(verts_bytes, {})
	defer vb->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("r3 textured quad PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	Quad_Push :: struct {
		verts:    u64,
		tex:      u32,
		smp_lin:  u32,
		smp_near: u32,
		lod:      f32,
	}
	#assert(size_of(Quad_Push) == 24)
	#assert(align_of(Quad_Push) == 8)
	#assert(offset_of(Quad_Push, verts) == 0)
	#assert(offset_of(Quad_Push, tex) == 8)
	#assert(offset_of(Quad_Push, smp_lin) == 12)
	#assert(offset_of(Quad_Push, smp_near) == 16)
	#assert(offset_of(Quad_Push, lod) == 20)

	vb_addr := u64(vb->gpuAddress())
	// Handle 0 is Linear|Clamp, handle 7 is Nearest|Repeat in OPLAT_SAMPLERS; upper 16 bits hold generation tags.
	p := Quad_Push{verts = vb_addr, tex = 0x1234_0000, smp_lin = 0xBEEF_0000, smp_near = 0xCAFE_0007, lod = 0.75}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)vb, {.Read})
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 6)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pipe.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = vb_addr, bytes = verts_bytes}},
		textures = {img},
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("r3 textured_quad parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_texture_array :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `#version 300 es
precision highp float;
push TexArr {
	texture2DArray arr;
	sampler smp;
	float layer;
} d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	ivec3 sz = textureSize(d.arr, 0);
	vec4 s = texture(d.arr, d.smp, vec3(v_uv, d.layer));
	vec4 f = texelFetch(d.arr, ivec3(1, 2, int(d.layer)), 0);
	fragColor = vec4(0.5 * (s.rgb + f.rgb), float(sz.z) * 0.25);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "r3_texarr.vert", vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "r3_texarr.frag", fm.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	AW, AH, ALAYERS :: 8, 8, 2
	arr_px := make([]u8, AW * AH * ALAYERS * 4)
	defer delete(arr_px)
	for layer in 0 ..< ALAYERS {
		for y in 0 ..< AH {
			for x in 0 ..< AW {
				i := ((layer * AH + y) * AW + x) * 4
				arr_px[i + 0] = u8(20 + x * 25 if layer == 0 else 220 - x * 20)
				arr_px[i + 1] = u8(220 - y * 20 if layer == 0 else 30 + y * 25)
				arr_px[i + 2] = u8(40 + layer * 140)
				arr_px[i + 3] = 255
			}
		}
	}
	n_levels := oksl.channel_level_count(AW, AH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, AW, AH, n_levels, ALAYERS))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, AW, AH, ALAYERS)
	img := oksl.Channel_Image{
		format = .Rgba8,
		pixels = arr_px,
		width  = AW,
		height = AH,
		layers = ALAYERS,
		stride = AW * 4,
		levels = levels[:n_levels - 1],
	}
	oksl.channel_build_levels(img)

	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	arr_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	arr_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&arr_ids[0], size_of(arr_ids)), {})
	defer arr_buf->release()
	tables_buf := make_metal_tables(device, arr_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	Push :: struct { arr, smp: u32, layer: f32 }
	p := Push{arr = 0x0003_0000, smp = 0x0007_0000, layer = 1.0}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)arr_buf, {.Read})
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {textures = {img}, samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("r3 texture_array parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_shadertoy_tex :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `uniform float uGain;
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord / iResolution.xy;
	fragColor = texture(iChannel0, uv) * uGain;
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "r3_st.vert", vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "r3_st.frag", fm.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(30 + x * 28)
			src_px[i + 1] = u8(240 - y * 24)
			src_px[i + 2] = u8((x ~ y) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{
		format = .Rgba8,
		pixels = src_px,
		width  = TW,
		height = TH,
		stride = TW * 4,
		levels = levels[:n_levels - 1],
	}
	oksl.channel_build_levels(img)

	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, channel_resolution = {{TW, TH, 1}, {}, {}, {}}})
	oksl.set_uniform(fm, rec, "uGain", {0.9})
	ub := device->newBufferWithBytes(rec, {})
	defer ub->release()

	St_Push :: struct { u: u64, t0, s0, t1, s1, t2, s2, t3, s3: u32 }
	#assert(size_of(St_Push) == 40)
	gpu_addr := u64(ub->gpuAddress())
	stp := St_Push{u = gpu_addr, t0 = 0x0009_0000, s0 = 0x000A_0000}
	push_bytes := slice.bytes_from_ptr(&stp, size_of(stp))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)ub, {.Read})
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = gpu_addr, bytes = rec}},
		textures = {img},
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("r3 shadertoy_tex parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_fixed_rule_textured :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue, label, fs_src: string, profile: oksl.Profile, is_sksl: bool) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = profile, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}

	vlib, vlok := compile_msl_lib(device, label, vm.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, label, fm.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(25 + x * 29)
			src_px[i + 1] = u8(230 - y * 22)
			src_px[i + 2] = u8(((x * 3 + y * 5) & 7) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{
		format = .Rgba8,
		pixels = src_px,
		width  = TW,
		height = TH,
		stride = TW * 4,
		levels = levels[:n_levels - 1],
	}
	oksl.channel_build_levels(img)

	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	if is_sksl {
		oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, channel_resolution = {{TW, TH, 1}, {}, {}, {}}})
		oksl.set_uniform(fm, rec, "uMix", {0.75})
		oksl.set_uniform(fm, rec, "uTint", {0.9, 0.7, 1.0, 1.0})
	} else {
		oksl.set_uniform(fm, rec, "uTint", {0.85, 0.95, 0.75, 1.0})
		oksl.set_uniform(fm, rec, "uBias", {0.12})
	}
	ub := device->newBufferWithBytes(rec, {})
	defer ub->release()

	Push_Pair :: struct { u: u64, tex, smp: u32 }
	#assert(size_of(Push_Pair) == 16)
	gpu_addr := u64(ub->gpuAddress())
	pp := Push_Pair{u = gpu_addr, tex = 0x0001_0000, smp = 0x0002_0000}
	push_bytes := slice.bytes_from_ptr(&pp, size_of(pp))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)ub, {.Read})
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 3)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = gpu_addr, bytes = rec}},
		textures = {img},
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("%s parity: max channel diff = %d (expected <= 2)", label, max_diff)
	return max_diff <= 2
}

render_and_check_fixed_rule_glsl :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	return render_and_check_fixed_rule_textured(device, queue, "fixed_rule_glsl", `#version 300 es
precision highp float;
uniform vec4 uTint;
uniform float uBias;
uniform sampler2D uTex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(uTex, v_uv) * uTint + vec4(uBias, uBias * 0.5, 0.0, 0.0);
}`, .Glsl, false)
}

render_and_check_fixed_rule_sksl :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	return render_and_check_fixed_rule_textured(device, queue, "fixed_rule_sksl", `uniform shader child;
uniform float uMix;
uniform float4 uTint;
half4 main(float2 coord) {
	half4 s = child.eval(coord * float2(0.5, 0.5));
	return mix(uTint, s, uMix);
}`, .Sksl, true)
}

render_and_check_fixed_rule_bool_and_matrices :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `#version 300 es
precision highp float;
uniform bool u_flag;
uniform bvec3 u_mask;
uniform bool u_flags[2];
uniform mat2 u_m2;
uniform mat3 u_m3;
uniform mat4 u_m4;
uniform mat2 u_m2_arr[2];
uniform mat3 u_m3_arr[2];
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec2 a = (u_m2 * u_m2_arr[u_flags[0] ? 0 : 1]) * v_uv;
	vec3 b = (u_m3 * u_m3_arr[u_flags[1] ? 1 : 0]) * vec3(v_uv, 1.0);
	vec4 c = u_m4 * vec4(a, b.x, 1.0);
	vec3 rgb = clamp(vec3(
		u_mask.x ? c.x : b.x,
		u_mask.y ? c.y : b.y,
		(u_flag && u_mask.z) ? c.z : b.z,
	), 0.0, 1.0);
	fragColor = vec4(rgb, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "fixed_bool_mat_vs", vm.msl)
	if !vlok { return false }
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "fixed_bool_mat_fs", fm.msl)
	if !flok { return false }
	defer flib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil { return false }
	defer vfn->release()
	defer ffn->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil { return false }
	defer pso->release()

	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	m2 := [4]f32{0.8, 0.15, -0.2, 0.9}
	m2_1 := [4]f32{0.6, 0.25, 0.1, 0.7}
	m3 := [9]f32{0.6, 0.1, 0.0,  -0.1, 0.7, 0.1,  0.15, 0.05, 0.8}
	m3_1 := [9]f32{0.5, 0.2, 0.0,  0.0, 0.8, 0.1,  0.2, 0.1, 0.6}
	m4 := [16]f32{0.9, 0.1, 0.0, 0.0,  0.0, 0.8, 0.1, 0.0,  0.1, 0.0, 0.7, 0.0,  0.15, 0.2, 0.25, 1.0}

	worst := 0
	for flag in 0 ..< 2 {
		for &b in rec { b = 0 }
		oksl.set_uniform(fm, rec, "u_flag", {f32(flag)})
		if flag == 0 {
			oksl.set_uniform(fm, rec, "u_mask", {1, 0, 1})
		} else {
			oksl.set_uniform(fm, rec, "u_mask", {0, 1, 1})
			if uf, ok := oksl.find_uniform(fm, "u_flag"); ok {
				(^u32)(&rec[uf.offset])^ = 7
			}
		}
		oksl.set_uniform(fm, rec, "u_flags", {f32(flag)}, 0)
		oksl.set_uniform(fm, rec, "u_flags", {f32(flag)}, 1)
		oksl.set_uniform(fm, rec, "u_m2", m2[:])
		oksl.set_uniform(fm, rec, "u_m3", m3[:])
		oksl.set_uniform(fm, rec, "u_m4", m4[:])
		oksl.set_uniform(fm, rec, "u_m2_arr", m2[:], 0)
		oksl.set_uniform(fm, rec, "u_m2_arr", m2_1[:], 1)
		oksl.set_uniform(fm, rec, "u_m3_arr", m3[:], 0)
		oksl.set_uniform(fm, rec, "u_m3_arr", m3_1[:], 1)

		ub := device->newBufferWithBytes(rec, {})
		defer ub->release()
		addr := u64(ub->gpuAddress())
		push_bytes := slice.bytes_from_ptr(&addr, size_of(addr))

		pass := MTL.RenderPassDescriptor.renderPassDescriptor()
		ca := pass->colorAttachments()->object(0)
		ca->setTexture(rt)
		ca->setLoadAction(.Clear)
		ca->setStoreAction(.Store)
		ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

		cb := queue->commandBuffer()
		enc := cb->renderCommandEncoderWithDescriptor(pass)
		enc->setRenderPipelineState(pso)
		enc->useResource(cast(^MTL.Resource)ub, {.Read})
		enc->setFragmentBytes(push_bytes, 0)
		enc->drawPrimitives(.Triangle, 0, 3)
		enc->endEncoding()
		cb->commit()
		cb->waitUntilCompleted()

		gpu_px := make([]u8, W * H * 4)
		defer delete(gpu_px)
		rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

		scratch: oksl.Scratch
		defer oksl.scratch_destroy(&scratch)
		cpu_px := make([]u8, W * H * 4)
		defer delete(cpu_px)
		oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = addr, bytes = rec}}})

		for i in 0 ..< len(cpu_px) {
			worst = max(worst, abs(int(gpu_px[i]) - int(cpu_px[i])))
		}
	}
	fmt.printfln("fixed_rule_bool_matrices parity: worst max channel diff = %d (expected <= 1)", worst)
	return worst <= 1
}

Compute_R4_Push :: struct {
	out_rgba8:   u32,
	accum_rgba8: u32,
	hist:        u64,
	size:        [2]u32,
}

Compute_R4_Push_GROUP_SIZE :: [3]u32{8, 8, 1}

#assert(size_of(Compute_R4_Push) == 24)
#assert(align_of(Compute_R4_Push) == 8)
#assert(offset_of(Compute_R4_Push, out_rgba8) == 0)
#assert(offset_of(Compute_R4_Push, accum_rgba8) == 4)
#assert(offset_of(Compute_R4_Push, hist) == 8)
#assert(offset_of(Compute_R4_Push, size) == 16)
#assert(Compute_R4_Push_GROUP_SIZE == [3]u32{8, 8, 1})

render_and_check_compute_storage_and_hist :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	comp_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push Compute_R4_Push {
	layout(rgba8) writeonly image2D out_rgba8;
	layout(rgba8) image2D accum_rgba8;
	uint* hist;
	uvec2 size;
} c;
void main() {
	uvec2 q = gl_GlobalInvocationID.xy;
	if (q.x >= c.size.x || q.y >= c.size.y) {
		return;
	}
	ivec2 p = ivec2(q);
	vec4 prev = imageLoad(c.accum_rgba8, p);
	float delta = float((q.x + q.y * 2u) & 7u) / 32.0;
	vec4 next = clamp(prev + vec4(delta, 0.125, 0.25, 0.0), vec4(0.0), vec4(1.0));
	imageStore(c.accum_rgba8, p, next);
	vec4 rgba = vec4(float(q.x) / float(c.size.x), float(q.y) / float(c.size.y), next.x, 1.0);
	imageStore(c.out_rgba8, p, rgba);
	uint bin = (q.x * 3u + q.y * 5u) & 7u;
	atomicAdd(c.hist[bin], 1u);
}`
	m, errs, ok := oksl.compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	lib, lok := compile_msl_lib(device, "r4_compute.comp", m.msl)
	if !lok {
		return false
	}
	defer lib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	fn := lib->newFunctionWithName(entry_ns)
	if fn == nil {
		fmt.eprintln("r4_compute: missing oksl_main")
		return false
	}
	defer fn->release()
	pso, perr := device->newComputePipelineStateWithFunction(fn)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("r4_compute: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	W, H :: 16, 16
	d_out := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	d_out->setUsage({.ShaderWrite})
	d_out->setStorageMode(.Shared)
	tex_out := device->newTextureWithDescriptor(d_out)
	if tex_out == nil {
		return false
	}
	defer tex_out->release()

	d_rw := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	d_rw->setUsage({.ShaderRead, .ShaderWrite})
	d_rw->setStorageMode(.Shared)
	tex_rw := device->newTextureWithDescriptor(d_rw)
	if tex_rw == nil {
		return false
	}
	defer tex_rw->release()

	rw_init := make([]u8, W * H * 4)
	defer delete(rw_init)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			rw_init[i + 0] = u8((x * 7 + y * 13 + 17) & 0x7F)
			rw_init[i + 1] = u8((x * 11 + y * 5 + 3) & 0x7F)
			rw_init[i + 2] = 30
			rw_init[i + 3] = 255
		}
	}
	tex_rw->replaceRegion(MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0, 0, raw_data(rw_init), W * 4, 0)

	hist_init: [8]u32
	hist_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&hist_init[0], size_of(hist_init)), {})
	if hist_buf == nil {
		return false
	}
	defer hist_buf->release()

	tex_ids := [2]MTL.ResourceID{tex_out->gpuResourceID(), tex_rw->gpuResourceID()}
	id_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer id_buf->release()
	tables_buf := make_metal_tables(device, id_buf)
	defer tables_buf->release()

	hist_addr := u64(hist_buf->gpuAddress())
	push := Compute_R4_Push{
		out_rgba8   = 0x0001_0000,
		accum_rgba8 = 0x0002_0001,
		hist        = hist_addr,
		size        = {W, H},
	}
	push_bytes := slice.bytes_from_ptr(&push, size_of(push))

	cb := queue->commandBuffer()
	enc := cb->computeCommandEncoder()
	enc->setComputePipelineState(pso)
	enc->useResource(cast(^MTL.Resource)tex_out, {.Write})
	enc->useResource(cast(^MTL.Resource)tex_rw, {.Read, .Write})
	enc->useResource(cast(^MTL.Resource)hist_buf, {.Read, .Write})
	enc->useResource(cast(^MTL.Resource)id_buf, {.Read})
	enc->setBytes(push_bytes, 0)
	enc->setBuffer(tables_buf, 0, 1)
	enc->dispatchThreadgroups(MTL.Size{2, 2, 1}, MTL.Size{8, 8, 1})
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_out := make([]u8, W * H * 4)
	defer delete(gpu_out)
	tex_out->getBytes(raw_data(gpu_out), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)
	gpu_rw := make([]u8, W * H * 4)
	defer delete(gpu_rw)
	tex_rw->getBytes(raw_data(gpu_rw), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)
	gpu_hist := ([^]u32)(hist_buf->contents())[:8]

	cpu_out := make([]u8, W * H * 4)
	defer delete(cpu_out)
	cpu_rw := make([]u8, W * H * 4)
	defer delete(cpu_rw)
	copy(cpu_rw, rw_init)
	cpu_hist: [8]u32
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_compute(&m.program, push_bytes, {2, 2, 1}, &scratch, {
		spans  = {{base = hist_addr, bytes = slice.to_bytes(cpu_hist[:])}},
		images = {
			0 = {data = cpu_out, width = W, height = H, format = .Rgba8},
			1 = {data = cpu_rw, width = W, height = H, format = .Rgba8},
		},
	})

	max_u8_diff := 0
	for i in 0 ..< len(cpu_out) {
		max_u8_diff = max(max_u8_diff, abs(int(gpu_out[i]) - int(cpu_out[i])))
	}
	max_rw_u8_diff := 0
	for i in 0 ..< len(cpu_rw) {
		max_rw_u8_diff = max(max_rw_u8_diff, abs(int(gpu_rw[i]) - int(cpu_rw[i])))
	}
	hist_ok := true
	for i in 0 ..< 8 {
		if gpu_hist[i] != cpu_hist[i] {
			fmt.eprintfln("r4 compute hist[%d]: gpu=%d cpu=%d", i, gpu_hist[i], cpu_hist[i])
			hist_ok = false
		}
	}
	fmt.printfln("r4 compute storage+hist parity: wo_rgba8 max_diff=%d (<=1), rw_rgba8 max_diff=%d (<=1), hist_exact=%v", max_u8_diff, max_rw_u8_diff, hist_ok)
	return max_u8_diff <= 1 && max_rw_u8_diff <= 1 && hist_ok
}

Nv12Push :: struct {
	source:      u32,
	destination: u64,
	ky:          [4]i32,
	ku:          [4]i32,
	kv:          [4]i32,
	size:        [4]u32,
}

Nv12Push_GROUP_SIZE :: [3]u32{8, 8, 1}

#assert(size_of(Nv12Push) == 80)
#assert(align_of(Nv12Push) == 8)
#assert(offset_of(Nv12Push, source) == 0)
#assert(offset_of(Nv12Push, destination) == 8)
#assert(offset_of(Nv12Push, ky) == 16)
#assert(offset_of(Nv12Push, ku) == 32)
#assert(offset_of(Nv12Push, kv) == 48)
#assert(offset_of(Nv12Push, size) == 64)
#assert(Nv12Push_GROUP_SIZE == [3]u32{8, 8, 1})

NV12_OPLAT_SRC :: #load("../../testdata/oplat/nv12.comp", string)

render_and_check_compute_nv12 :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	m, errs, ok := oksl.compile(NV12_OPLAT_SRC, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	lib, lok := compile_msl_lib(device, "r4_nv12.comp", m.msl)
	if !lok {
		return false
	}
	defer lib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	fn := lib->newFunctionWithName(entry_ns)
	if fn == nil {
		fmt.eprintln("r4_nv12: missing oksl_main")
		return false
	}
	defer fn->release()
	pso, perr := device->newComputePipelineStateWithFunction(fn)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("r4_nv12: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	W, H :: 34, 18
	Y_STRIDE :: 40
	CHROMA_OFFSET :: Y_STRIDE * H
	OUT_BYTES :: CHROMA_OFFSET + Y_STRIDE * (H / 2)

	rgba := make([]u8, W * H * 4)
	defer delete(rgba)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			rgba[i + 0] = u8((x * 37 + y * 13 + 7) & 0xFF)
			rgba[i + 1] = u8((x * 19 + y * 53 + 101) & 0xFF)
			rgba[i + 2] = u8((x * 71 + y * 29 + 211) & 0xFF)
			rgba[i + 3] = 255
		}
	}
	img := oksl.Channel_Image{format = .Rgba8, pixels = rgba, width = W, height = H, stride = W * 4}
	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	tex_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	dst_buf := device->newBufferWithLength(OUT_BYTES, {})
	if dst_buf == nil {
		return false
	}
	defer dst_buf->release()

	np := Nv12Push{
		source      = 0x0007_0000,
		destination = u64(dst_buf->gpuAddress()),
		ky          = {12000, 40300, 4100, (16 << 16) + (1 << 15)},
		ku          = {-6500, -21800, 28300, (128 << 18) + (1 << 17)},
		kv          = {28300, -25700, -2600, 255},
		size        = {W, H, Y_STRIDE, CHROMA_OFFSET},
	}
	push_bytes := slice.bytes_from_ptr(&np, size_of(np))

	gx := NS.UInteger(((Y_STRIDE / 8) + 7) / 8)
	gy := NS.UInteger(((H / 2) + 7) / 8)
	cb := queue->commandBuffer()
	enc := cb->computeCommandEncoder()
	enc->setComputePipelineState(pso)
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->useResource(cast(^MTL.Resource)dst_buf, {.Write})
	enc->setBytes(push_bytes, 0)
	enc->setBuffer(tables_buf, 0, 1)
	enc->dispatchThreadgroups(MTL.Size{gx, gy, 1}, MTL.Size{8, 8, 1})
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_out := ([^]u8)(dst_buf->contents())[:OUT_BYTES]
	cpu_words := make([]u32, OUT_BYTES / 4)
	defer delete(cpu_words)
	cpu_out := slice.to_bytes(cpu_words)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_compute(&m.program, push_bytes, {int(gx), int(gy), 1}, &scratch, {
		textures = {img},
		spans    = {{base = np.destination, bytes = cpu_out}},
	})

	max_diff := 0
	diffs := 0
	for y in 0 ..< H {
		for x in 0 ..< W {
			idx := y * Y_STRIDE + x
			d := abs(int(gpu_out[idx]) - int(cpu_out[idx]))
			if d > 0 {
				diffs += 1
			}
			max_diff = max(max_diff, d)
		}
	}
	for y in 0 ..< H / 2 {
		for x in 0 ..< W {
			idx := CHROMA_OFFSET + y * Y_STRIDE + x
			d := abs(int(gpu_out[idx]) - int(cpu_out[idx]))
			if d > 0 {
				diffs += 1
			}
			max_diff = max(max_diff, d)
		}
	}
	fmt.printfln("r4 compute nv12 parity: max byte diff = %d (expected <= 1), differing bytes = %d", max_diff, diffs)
	return max_diff <= 1
}

Inst_PA :: struct {
	model:  matrix[4, 4]f32,
	normal: matrix[3, 3]f32,
	uv:     matrix[2, 2]f32,
	tint:   [4]f32,
}

Shadow_Extra_PA :: struct {
	shadow: [4]matrix[4, 4]f32,
	m:      [2]matrix[3, 3]f32,
}

Draw_PA :: struct {
	verts:  u64,
	insts:  u64,
	extras: u64,
	m2:     [2]matrix[2, 2]f32,
	si:     i32,
	mi:     i32,
}

#assert(size_of(Inst_PA) == 144)
#assert(align_of(Inst_PA) == 16)
#assert(offset_of(Inst_PA, model) == 0)
#assert(offset_of(Inst_PA, normal) == 64)
#assert(offset_of(Inst_PA, uv) == 104)
#assert(offset_of(Inst_PA, tint) == 120)
#assert(size_of(Shadow_Extra_PA) == 336)
#assert(align_of(Shadow_Extra_PA) == 16)
#assert(offset_of(Shadow_Extra_PA, shadow) == 0)
#assert(offset_of(Shadow_Extra_PA, m) == 256)
#assert(size_of(Draw_PA) == 64)
#assert(align_of(Draw_PA) == 8)
#assert(offset_of(Draw_PA, verts) == 0)
#assert(offset_of(Draw_PA, insts) == 8)
#assert(offset_of(Draw_PA, extras) == 16)
#assert(offset_of(Draw_PA, m2) == 24)
#assert(offset_of(Draw_PA, si) == 56)
#assert(offset_of(Draw_PA, mi) == 60)

PA_VS_SRC :: `#version 300 es
precision highp float;
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
struct Inst_PA {
	mat4 model;
	mat3 normal;
	mat2 uv;
	vec4 tint;
};
struct Shadow_Extra_PA {
	mat4 shadow[4];
	mat3 m[2];
};
push Draw_PA {
	readonly Vertex_R2*       verts;
	readonly Inst_PA*         insts;
	readonly Shadow_Extra_PA* extras;
	mat2 m2[2];
	int  si;
	int  mi;
} draw;
layout(location = 0) out vec4 v_col;
void main() {
	Vertex_R2 v = draw.verts[gl_VertexID];
	Inst_PA ins = draw.insts[gl_InstanceID];
	int idx_s = (draw.si + gl_InstanceID) & 3;
	int idx_m = (draw.mi + gl_InstanceID) & 1;
	vec4 world = ins.model * vec4(v.pos, 1.0);
	gl_Position = draw.extras[0].shadow[idx_s] * world;
	vec3 n = (ins.normal * draw.extras[0].m[idx_m]) * vec3(0.4, 0.3, 0.5);
	vec2 u = draw.m2[idx_m] * (ins.uv * v.uv);
	vec4 sc = draw.extras[0].shadow[idx_s] * vec4(0.2, 0.3, 0.1, 1.0) + draw.extras[0].shadow[(idx_s + 2) & 3] * vec4(0.1, 0.2, 0.4, 1.0);
	v_col = vec4(clamp(ins.tint.rgb + n * 0.2 + vec3(u, 0.0) * 0.15 + sc.rgb * 0.25, 0.0, 1.0), ins.tint.a);
}
`

PA_FS_SRC :: `#version 300 es
precision highp float;
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
struct Inst_PA {
	mat4 model;
	mat3 normal;
	mat2 uv;
	vec4 tint;
};
struct Shadow_Extra_PA {
	mat4 shadow[4];
	mat3 m[2];
};
push Draw_PA {
	readonly Vertex_R2*       verts;
	readonly Inst_PA*         insts;
	readonly Shadow_Extra_PA* extras;
	mat2 m2[2];
	int  si;
	int  mi;
} draw;
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = v_col;
}
`

render_and_check_pointee_matrices :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	p, errs, ok := oksl.compile_pipeline({vertex = PA_VS_SRC, fragment = PA_FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	vlib, vok := compile_msl_lib(device, "pa_mats.vert", p.vertex.msl)
	if !vok {
		return false
	}
	defer vlib->release()
	flib, fok := compile_msl_lib(device, "pa_mats.frag", p.fragment.msl)
	if !fok {
		return false
	}
	defer flib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		fmt.eprintln("pa_mats: missing oksl_main in Metal library")
		return false
	}
	defer vfn->release()
	defer ffn->release()

	// Two axis-aligned quads drawn as two instances: inst 0 maps to x in [-1, 0], inst 1 to x in [0, 1].
	verts := [4]Vertex_R2{
		{pos = {-1, -1, 0.25}, uv = {0.2, 0.4}},
		{pos = {1, -1, 0.25}, uv = {0.8, 0.4}},
		{pos = {1, 1, 0.25}, uv = {0.8, 0.9}},
		{pos = {-1, 1, 0.25}, uv = {0.2, 0.9}},
	}
	indices := [6]u16{0, 1, 2, 0, 2, 3}
	insts := [2]Inst_PA{
		{
			model = matrix[4, 4]f32{
				0.5, 0, 0, -0.5,
				0, 1, 0, 0,
				0, 0, 1, 0,
				0, 0, 0, 1,
			},
			normal = matrix[3, 3]f32{
				0.5, 0.1, 0,
				0, 0.6, 0.1,
				0.2, 0, 0.4,
			},
			uv = matrix[2, 2]f32{
				0.6, 0.2,
				-0.1, 0.7,
			},
			tint = {0.15, 0.25, 0.35, 1.0},
		},
		{
			model = matrix[4, 4]f32{
				0.5, 0, 0, 0.5,
				0, 1, 0, 0,
				0, 0, 1, 0,
				0, 0, 0, 1,
			},
			normal = matrix[3, 3]f32{
				0.2, 0.4, 0,
				0.1, 0.3, 0.2,
				0, 0.5, 0.6,
			},
			uv = matrix[2, 2]f32{
				0.4, -0.2,
				0.3, 0.8,
			},
			tint = {0.45, 0.15, 0.2, 1.0},
		},
	}
	extra := Shadow_Extra_PA{
		shadow = {
			0 = matrix[4, 4]f32{0.8, 0.2, 0, 0.1,  0, 0.9, 0.1, -0.05,  0.1, 0, 0.7, 0.2,  0, 0, 0, 1},
			1 = matrix[4, 4]f32{1, 0, 0, 0.05,  0, 0.85, 0, -0.05,  0, 0, 0.9, 0.1,  0, 0, 0, 1},
			2 = matrix[4, 4]f32{0.9, 0, 0, -0.05,  0, 0.75, 0, 0.05,  0, 0, 0.8, 0.15,  0, 0, 0, 1},
			3 = matrix[4, 4]f32{0.7, -0.1, 0, 0.2,  0.1, 0.6, 0, 0.15,  0, 0.2, 0.5, 0.1,  0, 0, 0, 1},
		},
		m = {
			0 = matrix[3, 3]f32{0.8, 0.2, 0,  0, 0.9, 0.1,  0.1, 0, 0.7},
			1 = matrix[3, 3]f32{0.6, 0, 0.3,  0.2, 0.7, 0,  0, 0.3, 0.8},
		},
	}

	vb := device->newBufferWithBytes(slice.bytes_from_ptr(&verts[0], size_of(verts)), {})
	inb := device->newBufferWithBytes(slice.bytes_from_ptr(&insts[0], size_of(insts)), {})
	eb := device->newBufferWithBytes(slice.bytes_from_ptr(&extra, size_of(extra)), {})
	ib := device->newBufferWithBytes(slice.bytes_from_ptr(&indices[0], size_of(indices)), {})
	if vb == nil || inb == nil || eb == nil || ib == nil {
		return false
	}
	defer vb->release()
	defer inb->release()
	defer eb->release()
	defer ib->release()

	W :: 16
	H :: 16
	ctd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	ctd->setUsage({.RenderTarget})
	ctd->setStorageMode(.Shared)
	ctex := device->newTextureWithDescriptor(ctd)
	if ctex == nil {
		return false
	}
	defer ctex->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, perr := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("pa_mats: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(ctex)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 0})

	draw := Draw_PA{
		verts  = u64(vb->gpuAddress()),
		insts  = u64(inb->gpuAddress()),
		extras = u64(eb->gpuAddress()),
		m2 = {
			0 = matrix[2, 2]f32{1, 0.25,  -0.2, 0.8},
			1 = matrix[2, 2]f32{0.7, 0.3,  0.1, 0.9},
		},
		si = 1,
		mi = 1,
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(draw))

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)vb, {.Read})
	enc->useResource(cast(^MTL.Resource)inb, {.Read})
	enc->useResource(cast(^MTL.Resource)eb, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawIndexedPrimitives(.Triangle, len(indices), .UInt16, ib, 0, 2)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	ctex->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	spans := []oksl.Gpu_Span{
		{base = draw.verts, bytes = slice.bytes_from_ptr(&verts[0], size_of(verts))},
		{base = draw.insts, bytes = slice.bytes_from_ptr(&insts[0], size_of(insts))},
		{base = draw.extras, bytes = slice.bytes_from_ptr(&extra, size_of(extra))},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	cpu_px := make([][4]f32, W * H)
	defer delete(cpu_px)
	for inst_id in 0 ..< 2 {
		vpos: [len(verts)][4]f32
		vvar := make([]f32, len(verts) * p.vertex.varying_floats)
		defer delete(vvar)
		oksl.run_vertex(&p.vertex.program, push_bytes, nil, len(verts), vpos[:], vvar, &scratch, {spans = spans, instance = inst_id})
		x0, x1 := vpos[0].x, vpos[1].x
		y0, y1 := vpos[0].y, vpos[2].y
		c_vals: [4][4]f32
		for vi in 0 ..< 4 {
			c_vals[vi] = {vvar[vi * 4 + 0], vvar[vi * 4 + 1], vvar[vi * 4 + 2], vvar[vi * 4 + 3]}
		}
		for py in 0 ..< H {
			for px in 0 ..< W {
				ndcx := (f32(px) + 0.5) / f32(W) * 2.0 - 1.0
				ndcy := 1.0 - (f32(py) + 0.5) / f32(H) * 2.0
				if ndcx >= x0 && ndcx <= x1 && ndcy >= y0 && ndcy <= y1 {
					tx := (ndcx - x0) / (x1 - x0)
					ty := (ndcy - y0) / (y1 - y0)
					col: [4]f32
					for ch in 0 ..< 4 {
						bot := c_vals[0][ch] * (1 - tx) + c_vals[1][ch] * tx
						top := c_vals[3][ch] * (1 - tx) + c_vals[2][ch] * tx
						col[ch] = bot * (1 - ty) + top * ty
					}
					q_out: [4][4]f32
					q_sh: [1]oksl.Quad_Lanes
					q_orig := [1][2]i32{{i32(px), i32(py)}}
					v_rec := [16]f32{
						col[0], col[0], col[0], col[0],
						col[1], col[1], col[1], col[1],
						col[2], col[2], col[2], col[2],
						col[3], col[3], col[3], col[3],
					}
					tgts := [1][][4]f32{q_out[:]}
					oksl.run_fragment(&p.fragment.program, push_bytes, {count = 1, origin = q_orig[:], varyings = v_rec[:]}, tgts[:], q_sh[:], &scratch, {spans = spans})
					cpu_px[py * W + px] = q_out[0]
				}
			}
		}
	}

	max_diff := 0
	for i in 0 ..< W * H {
		for ch in 0 ..< 4 {
			cb := u8(clamp(int(cpu_px[i][ch] * 255.0 + 0.5), 0, 255))
			max_diff = max(max_diff, abs(int(gpu_px[i * 4 + ch]) - int(cb)))
		}
	}
	fmt.printfln("pa pointee matrices + arrays parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_pointee_handles :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src :: #load("../../testdata/oplat/pointee_handles.vert", string)
	fs_src :: #load("../../testdata/oplat/pointee_handles.frag", string)
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	vlib, vlok := compile_msl_lib(device, "pointee_handles.vert", pm.vertex.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "pointee_handles.frag", pm.fragment.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(20 + x * 30)
			src_px[i + 1] = u8(235 - y * 25)
			src_px[i + 2] = u8(((x * 7 + y * 3) & 7) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{
		format = .Rgba8,
		pixels = src_px,
		width  = TW,
		height = TH,
		stride = TW * 4,
		levels = levels[:n_levels - 1],
	}
	oksl.channel_build_levels(img)

	mtex := upload_metal_tex(device, img)
	if mtex == nil {
		return false
	}
	defer mtex->release()

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [1]MTL.ResourceID{mtex->gpuResourceID()}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	Ph_Vertex :: struct { pos, uv: [2]f32 }
	Ph_Mat :: struct { albedo, smp: u32, tint: [4]f32 }
	Ph_Push :: struct { mat, verts: u64 }
	verts := [6]Ph_Vertex{
		{{-1, 1}, {0, 0}}, {{-1, -1}, {0, 1}}, {{1, -1}, {1, 1}},
		{{-1, 1}, {0, 0}}, {{1, -1}, {1, 1}}, {{1, 1}, {1, 0}},
	}
	mat := Ph_Mat{
		albedo = 0x0015_0000 | 0,
		smp    = 0x002B_0000 | 0,
		tint   = {0.85, 0.9, 0.75, 1.0},
	}
	vb := device->newBufferWithBytes(slice.bytes_from_ptr(&verts[0], size_of(verts)), {})
	defer vb->release()
	mb := device->newBufferWithBytes(slice.bytes_from_ptr(&mat, size_of(mat)), {})
	defer mb->release()
	p := Ph_Push{mat = u64(mb->gpuAddress()), verts = u64(vb->gpuAddress())}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 1})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)vb, {.Read})
	enc->useResource(cast(^MTL.Resource)mb, {.Read})
	enc->useResource(cast(^MTL.Resource)mtex, {.Read})
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 6)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = p.mat, bytes = slice.bytes_from_ptr(&mat, size_of(mat))}, {base = p.verts, bytes = slice.bytes_from_ptr(&verts[0], size_of(verts))}},
		textures = {img},
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("pa pointee_handles parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_pointee_handle_arrays :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src :: `#version 300 es
struct Vertex { vec2 pos; vec2 uv; };
struct Mat { vec4 tint; texture2D maps[4]; sampler smp; };
push P { readonly Mat* mat; readonly Vertex* verts; } d;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = d.verts[gl_VertexID];
	v_uv = v.uv;
	gl_Position = vec4(v.pos, 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
struct Vertex { vec2 pos; vec2 uv; };
struct Mat { vec4 tint; texture2D maps[4]; sampler smp; };
push P { readonly Mat* mat; readonly Vertex* verts; } d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec4 c1 = texture(d.mat[0].maps[1], d.mat[0].smp, v_uv);
	vec4 c3 = texture(d.mat[0].maps[3], d.mat[0].smp, v_uv);
	fragColor = 0.5 * (c1 + c3) * d.mat[0].tint;
}
`
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	vlib, vlok := compile_msl_lib(device, "pointee_handle_arrays.vert", pm.vertex.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "pointee_handle_arrays.frag", pm.fragment.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 8, 8
	n_levels := oksl.channel_level_count(TW, TH)
	lvl_bytes := oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1)
	src_px: [4][]u8
	backing: [4][]u8
	levels: [4][oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	imgs: [4]oksl.Channel_Image
	mtex: [4]^MTL.Texture
	defer {
		for k in 0 ..< 4 {
			delete(src_px[k])
			delete(backing[k])
			if mtex[k] != nil {
				mtex[k]->release()
			}
		}
	}
	for k in 0 ..< 4 {
		src_px[k] = make([]u8, TW * TH * 4)
		for y in 0 ..< TH {
			for x in 0 ..< TW {
				i := (y * TW + x) * 4
				switch k {
				case 0:
					src_px[k][i + 0] = 250
					src_px[k][i + 1] = 20
					src_px[k][i + 2] = 20
				case 1:
					src_px[k][i + 0] = u8(30 + x * 28)
					src_px[k][i + 1] = u8(220 - y * 24)
					src_px[k][i + 2] = u8(40 + ((x + y) & 7) * 24)
				case 2:
					src_px[k][i + 0] = 20
					src_px[k][i + 1] = 240
					src_px[k][i + 2] = 20
				case 3:
					src_px[k][i + 0] = u8(230 - y * 24)
					src_px[k][i + 1] = u8(24 + x * 28)
					src_px[k][i + 2] = u8(210 - ((x * 3 + y) & 7) * 24)
				}
				src_px[k][i + 3] = 255
			}
		}
		backing[k] = make([]u8, lvl_bytes)
		oksl.channel_levels_layout(levels[k][:n_levels - 1], backing[k], .Rgba8, 4, TW, TH, 1)
		imgs[k] = oksl.Channel_Image{
			format = .Rgba8,
			pixels = src_px[k],
			width  = TW,
			height = TH,
			stride = TW * 4,
			levels = levels[k][:n_levels - 1],
		}
		oksl.channel_build_levels(imgs[k])
		mtex[k] = upload_metal_tex(device, imgs[k])
		if mtex[k] == nil {
			return false
		}
	}

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [4]MTL.ResourceID{
		mtex[0]->gpuResourceID(),
		mtex[1]->gpuResourceID(),
		mtex[2]->gpuResourceID(),
		mtex[3]->gpuResourceID(),
	}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	Pha_Vertex :: struct { pos, uv: [2]f32 }
	Pha_Mat :: struct { tint: [4]f32, maps: [4]u32, smp: u32 }
	Pha_Push :: struct { mat, verts: u64 }
	#assert(size_of(Pha_Mat) == 36)
	#assert(align_of(Pha_Mat) == 4)
	#assert(offset_of(Pha_Mat, tint) == 0)
	#assert(offset_of(Pha_Mat, maps) == 16)
	#assert(offset_of(Pha_Mat, smp) == 32)

	verts := [6]Pha_Vertex{
		{{-1, 1}, {0, 0}}, {{-1, -1}, {0, 1}}, {{1, -1}, {1, 1}},
		{{-1, 1}, {0, 0}}, {{1, -1}, {1, 1}}, {{1, 1}, {1, 0}},
	}
	mat := Pha_Mat{
		tint = {0.85, 0.9, 0.75, 1.0},
		maps = {0x0011_0000 | 0, 0x0022_0000 | 1, 0x0033_0000 | 2, 0x0044_0000 | 3},
		smp  = 0x0055_0000 | 0,
	}
	vb := device->newBufferWithBytes(slice.bytes_from_ptr(&verts[0], size_of(verts)), {})
	defer vb->release()
	mb := device->newBufferWithBytes(slice.bytes_from_ptr(&mat, size_of(mat)), {})
	defer mb->release()
	p := Pha_Push{mat = u64(mb->gpuAddress()), verts = u64(vb->gpuAddress())}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 0})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)vb, {.Read})
	enc->useResource(cast(^MTL.Resource)mb, {.Read})
	for k in 0 ..< 4 {
		enc->useResource(cast(^MTL.Resource)mtex[k], {.Read})
	}
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 6)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = p.mat, bytes = slice.bytes_from_ptr(&mat, size_of(mat))}, {base = p.verts, bytes = slice.bytes_from_ptr(&verts[0], size_of(verts))}},
		textures = imgs[:],
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("pa pointee_handle_arrays parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_ptr_neg_index :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src :: `#version 300 es
push PNI_Push {
	readonly vec4* rows;
	readonly uint* buf;
	uint base;
	int neg_i;
	uint wrap_s;
	uint ok_s;
} u;
void main() {
	vec2 pos[6] = vec2[6](
		vec2(-1.0,  1.0), vec2(-1.0, -1.0), vec2( 1.0, -1.0),
		vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0)
	);
	gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
push PNI_Push {
	readonly vec4* rows;
	readonly uint* buf;
	uint base;
	int neg_i;
	uint wrap_s;
	uint ok_s;
} u;
layout(location = 0) out vec4 fragColor;
vec4 Q(int i) { return u.rows[u.base + uint(i)]; }
uint rd(uint i) { return u.buf[i]; }
void main() {
	uint off = uint(u.neg_i);
	vec4 a = u.rows[u.base + uint(u.neg_i)];
	vec4 b = Q(-2);
	vec4 c = u.rows[u.base + off];
	uint d = rd(u.wrap_s + 1u);
	uint e = rd(u.ok_s + 1u);
	uint f = rd(u.base - 6u);
	fragColor = vec4(a.x * 0.25 + b.y * 0.25 + c.z * 0.25, float(d + e + f) / 255.0, a.w, 1.0);
}
`
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	vlib, vlok := compile_msl_lib(device, "ptr_neg_index.vert", pm.vertex.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "ptr_neg_index.frag", pm.fragment.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	Pni_Push :: struct {
		rows:   u64,
		buf:    u64,
		base:   u32,
		neg_i:  i32,
		wrap_s: u32,
		ok_s:   u32,
	}
	rows := [16][4]f32{}
	rows[8] = {0.1, 0.8, 0.2, 1.0}
	rows[9] = {0.6, 0.2, 0.4, 0.9}
	words := [8]u32{40, 10, 20, 30, 50, 60, 70, 80}

	rb := device->newBufferWithBytes(slice.bytes_from_ptr(&rows[0], size_of(rows)), {})
	defer rb->release()
	bb := device->newBufferWithBytes(slice.bytes_from_ptr(&words[0], size_of(words)), {})
	defer bb->release()

	push_val := Pni_Push{
		rows   = u64(rb->gpuAddress()),
		buf    = u64(bb->gpuAddress()),
		base   = 10,
		neg_i  = -1,
		wrap_s = 0xFFFF_FFFF,
		ok_s   = 2,
	}
	push_bytes := slice.bytes_from_ptr(&push_val, size_of(push_val))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 0})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)rb, {.Read})
	enc->useResource(cast(^MTL.Resource)bb, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setFragmentBytes(push_bytes, 0)
	enc->drawPrimitives(.Triangle, 0, 6)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans = {{base = push_val.rows, bytes = slice.bytes_from_ptr(&rows[0], size_of(rows))}, {base = push_val.buf, bytes = slice.bytes_from_ptr(&words[0], size_of(words))}},
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("pa ptr_neg_index parity: max channel diff = %d (expected <= 1)", max_diff)
	return max_diff <= 1
}

render_and_check_inlined_pointee_handle :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	vs_src :: `#version 300 es
struct Blk {
	vec4 tint;
	texture2D maps[3];
	sampler smp;
};
push Iph_Push {
	readonly Blk* block;
	readonly vec4* weights;
	uint base;
	int neg_i;
} u;
void main() {
	vec2 pos[6] = vec2[6](
		vec2(-1.0,  1.0), vec2(-1.0, -1.0), vec2( 1.0, -1.0),
		vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0)
	);
	gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
precision highp int;
struct Blk {
	vec4 tint;
	texture2D maps[3];
	sampler smp;
};
push Iph_Push {
	readonly Blk* block;
	readonly vec4* weights;
	uint base;
	int neg_i;
} u;
layout(location = 0) out vec4 fragColor;
vec4 at(ivec2 p) { return texelFetch(u.block[0].maps[2], p, 0); }
vec4 sample_at(vec2 uv) { return textureLod(u.block[0].maps[1], u.block[0].smp, uv, 0.0); }
vec4 weighted(ivec2 p, int i) { return texelFetch(u.block[0].maps[0], p, 0) * u.weights[u.base + uint(i)]; }
void main() {
	ivec2 p = ivec2(gl_FragCoord.xy) & ivec2(7);
	vec2 uv = gl_FragCoord.xy / 16.0;
	fragColor = (0.4 * at(p) + 0.35 * sample_at(uv) + 0.25 * weighted(p, u.neg_i)) * u.block[0].tint;
}
`
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	vlib, vlok := compile_msl_lib(device, "inlined_pointee_handle.vert", pm.vertex.msl)
	if !vlok {
		return false
	}
	defer vlib->release()
	flib, flok := compile_msl_lib(device, "inlined_pointee_handle.frag", pm.fragment.msl)
	if !flok {
		return false
	}
	defer flib->release()

	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	vfn := vlib->newFunctionWithName(entry_ns)
	ffn := flib->newFunctionWithName(entry_ns)
	if vfn == nil || ffn == nil {
		return false
	}
	defer vfn->release()
	defer ffn->release()

	TW, TH :: 8, 8
	n_levels := oksl.channel_level_count(TW, TH)
	lvl_bytes := oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1)
	src_px: [3][]u8
	backing: [3][]u8
	levels: [3][oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	imgs: [3]oksl.Channel_Image
	mtex: [3]^MTL.Texture
	defer {
		for k in 0 ..< 3 {
			delete(src_px[k])
			delete(backing[k])
			if mtex[k] != nil {
				mtex[k]->release()
			}
		}
	}
	for k in 0 ..< 3 {
		src_px[k] = make([]u8, TW * TH * 4)
		for y in 0 ..< TH {
			for x in 0 ..< TW {
				i := (y * TW + x) * 4
				switch k {
				case 0:
					src_px[k][i + 0] = u8(210 - y * 20)
					src_px[k][i + 1] = u8(40 + x * 24)
					src_px[k][i + 2] = u8(80)
				case 1:
					src_px[k][i + 0] = u8(30 + x * 28)
					src_px[k][i + 1] = u8(220 - y * 24)
					src_px[k][i + 2] = u8(40 + ((x + y) & 7) * 24)
				case 2:
					src_px[k][i + 0] = u8(240 - x * 24)
					src_px[k][i + 1] = u8(50 + y * 24)
					src_px[k][i + 2] = u8(190)
				}
				src_px[k][i + 3] = 255
			}
		}
		backing[k] = make([]u8, lvl_bytes)
		oksl.channel_levels_layout(levels[k][:n_levels - 1], backing[k], .Rgba8, 4, TW, TH, 1)
		imgs[k] = oksl.Channel_Image{
			format = .Rgba8,
			pixels = src_px[k],
			width  = TW,
			height = TH,
			stride = TW * 4,
			levels = levels[k][:n_levels - 1],
		}
		oksl.channel_build_levels(imgs[k])
		mtex[k] = upload_metal_tex(device, imgs[k])
		if mtex[k] == nil {
			return false
		}
	}

	smp_buf, smp_states := make_oplat_samplers(device)
	defer destroy_oplat_samplers(smp_buf, smp_states)

	tex_ids := [3]MTL.ResourceID{
		mtex[0]->gpuResourceID(),
		mtex[1]->gpuResourceID(),
		mtex[2]->gpuResourceID(),
	}
	tex_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer tex_buf->release()
	tables_buf := make_metal_tables(device, tex_buf)
	defer tables_buf->release()

	W, H :: 16, 16
	rd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, W, H, false)
	rd->setUsage({.RenderTarget})
	rd->setStorageMode(.Shared)
	rt := device->newTextureWithDescriptor(rd)
	defer rt->release()

	rpd := MTL.new(MTL.RenderPipelineDescriptor)
	defer rpd->release()
	rpd->setVertexFunction(vfn)
	rpd->setFragmentFunction(ffn)
	rpd->colorAttachments()->object(0)->setPixelFormat(.RGBA8Unorm)
	pso, _ := device->newRenderPipelineStateWithDescriptor(rpd)
	if pso == nil {
		return false
	}
	defer pso->release()

	Iph_Blk :: struct { tint: [4]f32, maps: [3]u32, smp: u32 }
	Iph_Push :: struct { block: u64, weights: u64, base: u32, neg_i: i32 }
	#assert(size_of(Iph_Blk) == 32)
	#assert(offset_of(Iph_Blk, maps) == 16)
	#assert(offset_of(Iph_Blk, smp) == 28)

	blk := Iph_Blk{
		tint = {0.9, 0.85, 0.95, 1.0},
		maps = {0x0011_0000 | 0, 0x0022_0000 | 1, 0x0033_0000 | 2},
		smp  = 0x0055_0000 | 0,
	}
	weights := [6][4]f32{}
	weights[3] = {0.7, 0.9, 0.5, 1.0}

	bb := device->newBufferWithBytes(slice.bytes_from_ptr(&blk, size_of(blk)), {})
	defer bb->release()
	wb := device->newBufferWithBytes(slice.bytes_from_ptr(&weights[0], size_of(weights)), {})
	defer wb->release()

	push_val := Iph_Push{block = u64(bb->gpuAddress()), weights = u64(wb->gpuAddress()), base = 4, neg_i = -1}
	push_bytes := slice.bytes_from_ptr(&push_val, size_of(push_val))

	pass := MTL.RenderPassDescriptor.renderPassDescriptor()
	ca := pass->colorAttachments()->object(0)
	ca->setTexture(rt)
	ca->setLoadAction(.Clear)
	ca->setStoreAction(.Store)
	ca->setClearColor(MTL.ClearColor{0, 0, 0, 0})

	cb := queue->commandBuffer()
	enc := cb->renderCommandEncoderWithDescriptor(pass)
	enc->setRenderPipelineState(pso)
	enc->useResource(cast(^MTL.Resource)bb, {.Read})
	enc->useResource(cast(^MTL.Resource)wb, {.Read})
	for k in 0 ..< 3 {
		enc->useResource(cast(^MTL.Resource)mtex[k], {.Read})
	}
	enc->useResource(cast(^MTL.Resource)tex_buf, {.Read})
	enc->setVertexBytes(push_bytes, 0)
	enc->setVertexBuffer(tables_buf, 0, 1)
	enc->setVertexBuffer(smp_buf, 0, 2)
	enc->setFragmentBytes(push_bytes, 0)
	enc->setFragmentBuffer(tables_buf, 0, 1)
	enc->setFragmentBuffer(smp_buf, 0, 2)
	enc->drawPrimitives(.Triangle, 0, 6)
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	rt->getBytes(raw_data(gpu_px), W * 4, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
		spans    = {{base = push_val.block, bytes = slice.bytes_from_ptr(&blk, size_of(blk))}, {base = push_val.weights, bytes = slice.bytes_from_ptr(&weights[0], size_of(weights))}},
		textures = imgs[:],
		samplers = oksl.OPLAT_SAMPLERS[:],
	})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("pa inlined_pointee_handle parity: max channel diff = %d (expected <= 2)", max_diff)
	return max_diff <= 2
}

render_and_check_compute_storage_rgba16f :: proc(device: ^MTL.Device, queue: ^MTL.CommandQueue) -> bool {
	src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Storage_F16 {
	layout(rgba16f) writeonly image2D f16_wo;
	layout(rgba16f) image2D f16_rw;
	ivec4* meta;
} c;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz_wo = imageSize(c.f16_wo);
	ivec2 sz_rw = imageSize(c.f16_rw);
	if (p == ivec2(0)) {
		c.meta[0] = ivec4(sz_wo, sz_rw);
	}
	if (p.x < sz_rw.x && p.y < sz_rw.y) {
		vec4 prev = imageLoad(c.f16_rw, p);
		vec4 next = prev * 1.5 + vec4(float(p.x) * 0.25, -float(p.y) * 0.5, 3.5, -0.25);
		imageStore(c.f16_rw, p, next);
		imageStore(c.f16_wo, p, next + vec4(1.0));
	}
}`
	Push_Data :: struct {
		f16_wo, f16_rw: u32,
		meta:           u64,
	}
	m, errs, ok := oksl.compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	lib, lok := compile_msl_lib(device, "storage_rgba16f.comp", m.msl)
	if !lok {
		return false
	}
	defer lib->release()
	entry_ns := NS.to_ns_string(oksl.MSL_ENTRY)
	defer entry_ns->release()
	fn := lib->newFunctionWithName(entry_ns)
	if fn == nil {
		fmt.eprintln("storage_rgba16f: missing oksl_main")
		return false
	}
	defer fn->release()
	pso, perr := device->newComputePipelineStateWithFunction(fn)
	if pso == nil {
		msg := NS.to_odin_string(perr->localizedDescription(), context.temp_allocator) if perr != nil else "unknown PSO error"
		fmt.eprintfln("storage_rgba16f: PSO failed: %s", msg)
		return false
	}
	defer pso->release()

	W, H :: 8, 8
	make_tex :: proc(device: ^MTL.Device, rw: bool) -> ^MTL.Texture {
		td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA16Float, W, H, false)
		td->setUsage({.ShaderRead, .ShaderWrite} if rw else {.ShaderWrite})
		td->setStorageMode(.Shared)
		return device->newTextureWithDescriptor(td)
	}

	tex_f16_wo := make_tex(device, false)
	if tex_f16_wo == nil { return false }
	defer tex_f16_wo->release()
	tex_f16_rw := make_tex(device, true)
	if tex_f16_rw == nil { return false }
	defer tex_f16_rw->release()

	f16_rw_init := make([][4]f16, W * H)
	defer delete(f16_rw_init)
	for y in 0 ..< H {
		for x in 0 ..< W {
			f16_rw_init[y * W + x] = {f16(-0.5 + f32(x) * 0.25), f16(1.5 - f32(y) * 0.125), f16(0.5), f16(2.0)}
		}
	}
	tex_f16_rw->replaceRegion(MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0, 0, raw_data(f16_rw_init), W * 8, 0)

	meta_init: [1][4]i32
	meta_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&meta_init[0], size_of(meta_init)), {})
	if meta_buf == nil { return false }
	defer meta_buf->release()

	tex_ids := [2]MTL.ResourceID{tex_f16_wo->gpuResourceID(), tex_f16_rw->gpuResourceID()}
	id_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&tex_ids[0], size_of(tex_ids)), {})
	defer id_buf->release()
	tables_buf := make_metal_tables(device, id_buf)
	defer tables_buf->release()

	push := Push_Data{
		f16_wo = 0,
		f16_rw = 1,
		meta   = u64(meta_buf->gpuAddress()),
	}
	push_bytes := slice.bytes_from_ptr(&push, size_of(push))

	cb := queue->commandBuffer()
	enc := cb->computeCommandEncoder()
	enc->setComputePipelineState(pso)
	enc->useResource(cast(^MTL.Resource)tex_f16_wo, {.Write})
	enc->useResource(cast(^MTL.Resource)tex_f16_rw, {.Read, .Write})
	enc->useResource(cast(^MTL.Resource)meta_buf, {.Read, .Write})
	enc->useResource(cast(^MTL.Resource)id_buf, {.Read})
	enc->setBytes(push_bytes, 0)
	enc->setBuffer(tables_buf, 0, 1)
	enc->dispatchThreadgroups(MTL.Size{2, 2, 1}, MTL.Size{4, 4, 1})
	enc->endEncoding()
	cb->commit()
	cb->waitUntilCompleted()

	gpu_f16_wo := make([][4]f16, W * H)
	defer delete(gpu_f16_wo)
	gpu_f16_rw := make([][4]f16, W * H)
	defer delete(gpu_f16_rw)
	tex_f16_wo->getBytes(raw_data(gpu_f16_wo), W * 8, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)
	tex_f16_rw->getBytes(raw_data(gpu_f16_rw), W * 8, MTL.Region{origin = {0, 0, 0}, size = {W, H, 1}}, 0)
	gpu_meta := ([^][4]i32)(meta_buf->contents())[:1]

	cpu_f16_wo := make([][4]f16, W * H)
	defer delete(cpu_f16_wo)
	cpu_f16_rw := slice.clone(f16_rw_init)
	defer delete(cpu_f16_rw)
	cpu_meta: [1][4]i32
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	oksl.run_compute(&m.program, push_bytes, {2, 2, 1}, &scratch, {
		spans  = {{base = push.meta, bytes = slice.to_bytes(cpu_meta[:])}},
		images = {
			0 = {data = slice.to_bytes(cpu_f16_wo), width = W, height = H, format = .Rgba16f},
			1 = {data = slice.to_bytes(cpu_f16_rw), width = W, height = H, format = .Rgba16f},
		},
	})

	max_f16 := f32(0)
	for i in 0 ..< len(cpu_f16_wo) {
		for ch in 0 ..< 4 {
			max_f16 = max(max_f16, math.abs(f32(gpu_f16_wo[i][ch]) - f32(cpu_f16_wo[i][ch])))
			max_f16 = max(max_f16, math.abs(f32(gpu_f16_rw[i][ch]) - f32(cpu_f16_rw[i][ch])))
		}
	}
	meta_ok := gpu_meta[0] == cpu_meta[0]

	// Second & third dispatches: 2-level RGBA16Float mip chain matching oplat's level views,
	// with slot 1 holding both sampled and storage entries for mip level 1, compared against oksl.run_compute.
	mip_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Mip_2D {
	texture2D src_tex;
	layout(rgba16f) writeonly image2D dst_mip;
} m;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = imageSize(m.dst_mip);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	ivec2 s0 = p * 2;
	vec4 sum = texelFetch(m.src_tex, s0 + ivec2(0, 0), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(1, 0), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(0, 1), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(1, 1), 0);
	imageStore(m.dst_mip, p, sum * 0.25);
}`
	read_mip_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Read_Mip {
	texture2D src_tex;
	layout(rgba16f) writeonly image2D dst;
} r;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = imageSize(r.dst);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	imageStore(r.dst, p, texelFetch(r.src_tex, p, 0) * 2.0);
}`
	mm, merrs, mok := oksl.compile(mip_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(mm)
	if !mok {
		fmt.eprint(oksl.format_errors(merrs))
		return false
	}
	rm, rerrs, rok := oksl.compile(read_mip_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(rm)
	if !rok {
		fmt.eprint(oksl.format_errors(rerrs))
		return false
	}
	mlib, mlok := compile_msl_lib(device, "mip1_2d.comp", mm.msl)
	if !mlok { return false }
	defer mlib->release()
	mfn := mlib->newFunctionWithName(entry_ns)
	if mfn == nil { return false }
	defer mfn->release()
	mpso, _ := device->newComputePipelineStateWithFunction(mfn)
	if mpso == nil { return false }
	defer mpso->release()

	rlib, rlok := compile_msl_lib(device, "read_mip1_2d.comp", rm.msl)
	if !rlok { return false }
	defer rlib->release()
	rfn := rlib->newFunctionWithName(entry_ns)
	if rfn == nil { return false }
	defer rfn->release()
	rpso, _ := device->newComputePipelineStateWithFunction(rfn)
	if rpso == nil { return false }
	defer rpso->release()

	MW, MH :: 8, 8
	MW1, MH1 :: 4, 4
	mtd := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA16Float, MW, MH, false)
	mtd->setMipmapLevelCount(2)
	mtd->setUsage({.ShaderRead, .ShaderWrite})
	mtd->setStorageMode(.Shared)
	mip_tex := device->newTextureWithDescriptor(mtd)
	if mip_tex == nil { return false }
	defer mip_tex->release()

	mip1_view := mip_tex->newTextureViewWithPixelFormat(.RGBA16Float, ._2D, NS._NSRange{location = 1, length = 1}, NS._NSRange{location = 0, length = 1})
	if mip1_view == nil { return false }
	defer mip1_view->release()

	out_td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA16Float, MW1, MH1, false)
	out_td->setUsage({.ShaderWrite})
	out_td->setStorageMode(.Shared)
	mip_out := device->newTextureWithDescriptor(out_td)
	if mip_out == nil { return false }
	defer mip_out->release()

	mip0_data := make([][4]f16, MW * MH)
	defer delete(mip0_data)
	for y in 0 ..< MH {
		for x in 0 ..< MW {
			mip0_data[y * MW + x] = {f16(x), f16(y * 2), f16(0.5 * f32((x + y) & 3)), f16(1.0)}
		}
	}
	mip_tex->replaceRegion(MTL.Region{origin = {0, 0, 0}, size = {MW, MH, 1}}, 0, 0, raw_data(mip0_data), MW * 8, 0)

	m_ids := [3]MTL.ResourceID{mip_tex->gpuResourceID(), mip1_view->gpuResourceID(), mip_out->gpuResourceID()}
	m_id_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&m_ids[0], size_of(m_ids)), {})
	defer m_id_buf->release()
	m_tables := make_metal_tables(device, m_id_buf)
	defer m_tables->release()

	Mip_Push :: struct {
		src_tex, dst_mip: u32,
	}
	mp := Mip_Push{src_tex = 0, dst_mip = 1}
	mp_bytes := slice.bytes_from_ptr(&mp, size_of(mp))
	rp := Mip_Push{src_tex = 1, dst_mip = 2}
	rp_bytes := slice.bytes_from_ptr(&rp, size_of(rp))

	mcb := queue->commandBuffer()
	menc := mcb->computeCommandEncoder()
	menc->setComputePipelineState(mpso)
	menc->useResource(cast(^MTL.Resource)mip_tex, {.Read})
	menc->useResource(cast(^MTL.Resource)mip1_view, {.Read, .Write})
	menc->useResource(cast(^MTL.Resource)mip_out, {.Write})
	menc->useResource(cast(^MTL.Resource)m_id_buf, {.Read})
	menc->setBytes(mp_bytes, 0)
	menc->setBuffer(m_tables, 0, 1)
	menc->dispatchThreadgroups(MTL.Size{1, 1, 1}, MTL.Size{4, 4, 1})
	menc->memoryBarrierWithScope({.Textures})
	menc->setComputePipelineState(rpso)
	menc->setBytes(rp_bytes, 0)
	menc->setBuffer(m_tables, 0, 1)
	menc->dispatchThreadgroups(MTL.Size{1, 1, 1}, MTL.Size{4, 4, 1})
	menc->endEncoding()
	mcb->commit()
	mcb->waitUntilCompleted()

	gpu_mip1 := make([][4]f16, MW1 * MH1)
	defer delete(gpu_mip1)
	mip_tex->getBytes(raw_data(gpu_mip1), MW1 * 8, MTL.Region{origin = {0, 0, 0}, size = {MW1, MH1, 1}}, 1)
	gpu_mip_out := make([][4]f16, MW1 * MH1)
	defer delete(gpu_mip_out)
	mip_out->getBytes(raw_data(gpu_mip_out), MW1 * 8, MTL.Region{origin = {0, 0, 0}, size = {MW1, MH1, 1}}, 0)

	cpu_mip1 := make([][4]f16, MW1 * MH1)
	defer delete(cpu_mip1)
	cpu_mip_out := make([][4]f16, MW1 * MH1)
	defer delete(cpu_mip_out)
	cpu_textures := [2]oksl.Channel_Image{
		0 = {format = .Rgba16f, pixels = slice.to_bytes(mip0_data), width = MW, height = MH, stride = MW * 8},
		1 = {format = .Rgba16f, pixels = slice.to_bytes(cpu_mip1), width = MW1, height = MH1, stride = MW1 * 8},
	}
	cpu_images := [3]oksl.Storage_Image{
		1 = {data = slice.to_bytes(cpu_mip1), width = MW1, height = MH1, format = .Rgba16f},
		2 = {data = slice.to_bytes(cpu_mip_out), width = MW1, height = MH1, format = .Rgba16f},
	}
	oksl.run_compute(&mm.program, mp_bytes, {1, 1, 1}, &scratch, {textures = cpu_textures[:], images = cpu_images[:]})
	oksl.run_compute(&rm.program, rp_bytes, {1, 1, 1}, &scratch, {textures = cpu_textures[:], images = cpu_images[:]})

	max_mip_diff := f32(0)
	for i in 0 ..< len(cpu_mip1) {
		for ch in 0 ..< 4 {
			max_mip_diff = max(max_mip_diff, math.abs(f32(gpu_mip1[i][ch]) - f32(cpu_mip1[i][ch])))
			max_mip_diff = max(max_mip_diff, math.abs(f32(gpu_mip_out[i][ch]) - f32(cpu_mip_out[i][ch])))
		}
	}

	// Fourth check: dual-format (rgba8 + rgba16f) shader with the same handle in both fields.
	dual_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Dual_Fmt {
	layout(rgba8) writeonly image2D dst8;
	layout(rgba16f) writeonly image2D dst16;
	uint mode;
} d;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = d.mode == 0u ? imageSize(d.dst8) : imageSize(d.dst16);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	if (d.mode == 0u) {
		imageStore(d.dst8, p, vec4(float(p.x) * 0.25, float(p.y) * 0.25, 0.5, 1.0));
	} else {
		imageStore(d.dst16, p, vec4(-2.0 + float(p.x) * 0.5, 4.5 - float(p.y) * 0.25, 0.25, 1.0));
	}
}`
	dm, derrs, dok := oksl.compile(dual_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(dm)
	if !dok {
		fmt.eprint(oksl.format_errors(derrs))
		return false
	}
	dlib, dlok := compile_msl_lib(device, "dual_fmt.comp", dm.msl)
	if !dlok { return false }
	defer dlib->release()
	dfn := dlib->newFunctionWithName(entry_ns)
	if dfn == nil { return false }
	defer dfn->release()
	dpso, _ := device->newComputePipelineStateWithFunction(dfn)
	if dpso == nil { return false }
	defer dpso->release()

	DW, DH :: 4, 4
	d8_td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA8Unorm, DW, DH, false)
	d8_td->setUsage({.ShaderWrite})
	d8_td->setStorageMode(.Shared)
	d8_tex := device->newTextureWithDescriptor(d8_td)
	if d8_tex == nil { return false }
	defer d8_tex->release()

	d16_td := MTL.TextureDescriptor.texture2DDescriptorWithPixelFormat(.RGBA16Float, DW, DH, false)
	d16_td->setUsage({.ShaderWrite})
	d16_td->setStorageMode(.Shared)
	d16_tex := device->newTextureWithDescriptor(d16_td)
	if d16_tex == nil { return false }
	defer d16_tex->release()

	d_ids := [2]MTL.ResourceID{d8_tex->gpuResourceID(), d16_tex->gpuResourceID()}
	d_id_buf := device->newBufferWithBytes(slice.bytes_from_ptr(&d_ids[0], size_of(d_ids)), {})
	defer d_id_buf->release()
	d_tables := make_metal_tables(device, d_id_buf)
	defer d_tables->release()

	Dual_Push :: struct {
		dst8, dst16, mode: u32,
	}
	dp0 := Dual_Push{dst8 = 0, dst16 = 0, mode = 0}
	dp1 := Dual_Push{dst8 = 1, dst16 = 1, mode = 1}
	dp0_bytes := slice.bytes_from_ptr(&dp0, size_of(dp0))
	dp1_bytes := slice.bytes_from_ptr(&dp1, size_of(dp1))

	dcb := queue->commandBuffer()
	denc := dcb->computeCommandEncoder()
	denc->setComputePipelineState(dpso)
	denc->useResource(cast(^MTL.Resource)d8_tex, {.Write})
	denc->useResource(cast(^MTL.Resource)d16_tex, {.Write})
	denc->useResource(cast(^MTL.Resource)d_id_buf, {.Read})
	denc->setBuffer(d_tables, 0, 1)
	denc->setBytes(dp0_bytes, 0)
	denc->dispatchThreadgroups(MTL.Size{1, 1, 1}, MTL.Size{4, 4, 1})
	denc->setBytes(dp1_bytes, 0)
	denc->dispatchThreadgroups(MTL.Size{1, 1, 1}, MTL.Size{4, 4, 1})
	denc->endEncoding()
	dcb->commit()
	dcb->waitUntilCompleted()

	gpu_d8 := make([]u8, DW * DH * 4)
	defer delete(gpu_d8)
	gpu_d16 := make([][4]f16, DW * DH)
	defer delete(gpu_d16)
	d8_tex->getBytes(raw_data(gpu_d8), DW * 4, MTL.Region{origin = {0, 0, 0}, size = {DW, DH, 1}}, 0)
	d16_tex->getBytes(raw_data(gpu_d16), DW * 8, MTL.Region{origin = {0, 0, 0}, size = {DW, DH, 1}}, 0)

	cpu_d8 := make([]u8, DW * DH * 4)
	defer delete(cpu_d8)
	cpu_d16 := make([][4]f16, DW * DH)
	defer delete(cpu_d16)
	d_imgs := [2]oksl.Storage_Image{
		0 = {data = cpu_d8, width = DW, height = DH, format = .Rgba8},
		1 = {data = slice.to_bytes(cpu_d16), width = DW, height = DH, format = .Rgba16f},
	}
	oksl.run_compute(&dm.program, dp0_bytes, {1, 1, 1}, &scratch, {images = d_imgs[:]})
	oksl.run_compute(&dm.program, dp1_bytes, {1, 1, 1}, &scratch, {images = d_imgs[:]})

	dual_u8 := 0
	for i in 0 ..< len(cpu_d8) {
		dual_u8 = max(dual_u8, abs(int(gpu_d8[i]) - int(cpu_d8[i])))
	}
	dual_f16 := f32(0)
	for i in 0 ..< len(cpu_d16) {
		for ch in 0 ..< 4 {
			dual_f16 = max(dual_f16, math.abs(f32(gpu_d16[i][ch]) - f32(cpu_d16[i][ch])))
		}
	}

	fmt.printfln("storage_rgba16f parity: f16=%.6f (==0), mip=%.6f (==0), dual_u8=%d (<=1), dual_f16=%.6f (==0), meta_exact=%v",
		max_f16, max_mip_diff, dual_u8, dual_f16, meta_ok)
	return max_f16 == 0 && max_mip_diff == 0 && dual_u8 <= 1 && dual_f16 == 0 && meta_ok
}
