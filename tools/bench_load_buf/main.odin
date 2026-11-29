package bench_load_buf

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import oksl "../.."

VERT_BATCH :: 4096
VERT_TOTAL :: 102400
NUM_JOINTS :: 64
RUNS :: 7

Vert :: struct {
	pos:   [3]f32,
	norm:  [3]f32,
	uv:    [2]f32,
	joint: u32,
}

Joint :: struct {
	c0: [4]f32,
	c1: [4]f32,
	c2: [4]f32,
	c3: [4]f32,
}

Draw :: struct {
	scale: [4]f32,
}

Bench_Push :: struct {
	pad0:   u64,
	pad1:   u64,
	pad2:   u64,
	pad3:   u64,
	verts:  u64,
	joints: u64,
	draw:   u64,
}

SHADER_SRC :: `#version 310 es
struct Vert {
	vec3 pos;
	vec3 norm;
	vec2 uv;
	uint joint;
};
struct Joint {
	vec4 c0;
	vec4 c1;
	vec4 c2;
	vec4 c3;
};
struct Draw {
	vec4 scale;
};
push BenchPush {
	readonly vec4* pad0;
	readonly vec4* pad1;
	readonly vec4* pad2;
	readonly vec4* pad3;
	readonly Vert* verts;
	readonly Joint* joints;
	readonly Draw* draw;
} u;
layout(location = 0) out vec4 v_out;
void main() {
	int vi = gl_VertexID;
	Vert v = u.verts[vi];
	Joint j = u.joints[v.joint];
	mat4 m = mat4(j.c0, j.c1, j.c2, j.c3);
	vec4 p = m * vec4(v.pos, 1.0);
	gl_Position = p * u.draw[0].scale;
	v_out = vec4(v.norm + vec3(v.uv, float(v.joint & 7u)), 1.0);
}
`

main :: proc() {
	passes := 0
	counting := false
	if len(os.args) > 1 {
		arg := os.args[1]
		if strings.has_prefix(arg, "count:") {
			n, ok := strconv.parse_int(arg[len("count:"):])
			if !ok || n < 0 {
				fmt.eprintfln("bad count arg: %s", arg)
				os.exit(1)
			}
			passes = n
			counting = true
		} else {
			fmt.eprintfln("usage: bench_load_buf [count:N]")
			os.exit(1)
		}
	}

	m, errs, ok := oksl.compile(SHADER_SRC, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	if !ok {
		fmt.eprintfln("compile failed: %s", oksl.format_errors(errs, context.temp_allocator))
		os.exit(1)
	}
	defer oksl.destroy(m)

	when ODIN_OS != .Windows && #config(OKSL_JIT, true) {
		if m.program.jit_body == nil {
			fmt.eprintln("expected JIT compilation (jit_body == nil)")
			os.exit(1)
		}
	}

	verts := make([]Vert, VERT_BATCH)
	defer delete(verts)
	for i in 0 ..< VERT_BATCH {
		fi := f32(i)
		verts[i] = Vert {
			pos   = {fi * 0.01 - 1.5, fi * 0.02 + 0.5, fi * 0.005 - 0.25},
			norm  = {0.25, -0.5, fi * 0.001 + 0.125},
			uv    = {fi * 0.0025, 1.0 - fi * 0.00125},
			joint = u32((i * 7 + (i >> 3)) % NUM_JOINTS),
		}
	}

	joints := make([]Joint, NUM_JOINTS)
	defer delete(joints)
	for j in 0 ..< NUM_JOINTS {
		fj := f32(j + 1) * 0.05
		joints[j] = Joint {
			c0 = {1.0 + fj, 0.1, -0.2, 0.0},
			c1 = {-0.1, 1.0 - fj * 0.25, 0.3, 0.0},
			c2 = {0.2, -0.3, 1.0 + fj * 0.5, 0.0},
			c3 = {fj, -fj * 0.5, 0.25, 1.0},
		}
	}

	draw := Draw{scale = {0.5, 0.75, 1.25, 1.0}}
	pb := Bench_Push {
		verts  = 0x1000_0000,
		joints = 0x2000_0000,
		draw   = 0x3000_0000,
	}
	spans := [3]oksl.Gpu_Span {
		{base = pb.verts, bytes = slice.bytes_from_ptr(raw_data(verts), len(verts) * size_of(Vert))},
		{base = pb.joints, bytes = slice.bytes_from_ptr(raw_data(joints), len(joints) * size_of(Joint))},
		{base = pb.draw, bytes = slice.bytes_from_ptr(&draw, size_of(Draw))},
	}
	uniforms := slice.bytes_from_ptr(&pb, size_of(Bench_Push))

	pos := make([][4]f32, VERT_BATCH)
	defer delete(pos)
	varyings := make([]f32, VERT_BATCH * m.program.varying_floats)
	defer delete(varyings)

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	run_pass :: proc(p: ^oksl.Program, uniforms: []u8, spans: []oksl.Gpu_Span, pos: [][4]f32, varyings: []f32, scratch: ^oksl.Scratch) {
		for done := 0; done < VERT_TOTAL; done += VERT_BATCH {
			oksl.run_vertex(p, uniforms, nil, VERT_BATCH, pos, varyings, scratch, {spans = spans})
		}
	}

	if counting {
		for _ in 0 ..< passes {
			run_pass(&m.program, uniforms, spans[:], pos, varyings, &scratch)
		}
		return
	}

	// Verify bit-for-bit against interpreter on one full batch.
	pos_i := make([][4]f32, VERT_BATCH)
	defer delete(pos_i)
	var_i := make([]f32, VERT_BATCH * m.program.varying_floats)
	defer delete(var_i)

	oksl.run_vertex(&m.program, uniforms, nil, VERT_BATCH, pos, varyings, &scratch, {spans = spans[:]})
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	oksl.run_vertex(&m.program, uniforms, nil, VERT_BATCH, pos_i, var_i, &scratch, {spans = spans[:]})
	m.program.jit_body, m.program.jit_init = sb, si

	for i in 0 ..< VERT_BATCH {
		if transmute([4]u32)pos[i] != transmute([4]u32)pos_i[i] {
			fmt.eprintfln("pos mismatch at vertex %d: jit=%v interp=%v", i, pos[i], pos_i[i])
			os.exit(1)
		}
	}
	for i in 0 ..< len(varyings) {
		if transmute(u32)varyings[i] != transmute(u32)var_i[i] {
			fmt.eprintfln("varying mismatch at %d: jit=%v interp=%v", i, varyings[i], var_i[i])
			os.exit(1)
		}
	}

	// Warmup + timed passes.
	run_pass(&m.program, uniforms, spans[:], pos, varyings, &scratch)
	times: [RUNS]f64
	for r in 0 ..< RUNS {
		t0 := time.tick_now()
		run_pass(&m.program, uniforms, spans[:], pos, varyings, &scratch)
		times[r] = time.duration_milliseconds(time.tick_diff(t0, time.tick_now()))
	}
	slice.sort(times[:])
	p50 := times[RUNS / 2]
	worst := times[RUNS - 1]
	fmt.printfln(
		"bench_load_buf: %d B jit_mem, check OK (bit-identical), p50 %7.3f ms, worst %7.3f ms, %6.2f ns/vert (%d verts)",
		len(m.program.jit_mem),
		p50,
		worst,
		p50 * 1e6 / f64(VERT_TOTAL),
		VERT_TOTAL,
	)
}
