package oksl

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"

@(private = "file")
expect_jit :: proc(t: ^testing.T, p: ^Program, name: string, loc := #caller_location) {
	when JIT_ENABLED {
		testing.expectf(t, p.jit_body != nil, "%s: expected JIT compilation (jit_body != nil)", name, loc = loc)
	}
}

@(private = "file")
oplat_spv_counter: int

@(private = "file")
has_error_code :: proc(errs: []Error, code: Error_Code) -> bool {
	for e in errs {
		if e.code == code {
			return true
		}
	}
	return false
}

@(private = "file")
expect_spirv_v13 :: proc(t: ^testing.T, name: string, words: []u32, loc := #caller_location) {
	if _, _, _, err := os.process_exec({command = {"spirv-val", "--version"}}, context.temp_allocator); err != nil {
		return
	}
	dir := os.temp_directory(context.temp_allocator) or_else "/tmp"
	out := fmt.tprintf("%s/oksl_oplat_test_%d_%d.spv", dir, os.get_pid(), sync.atomic_add(&oplat_spv_counter, 1))
	_ = os.write_entire_file(out, ([^]u8)(raw_data(words))[:len(words) * 4])
	state, stdout, stderr, err := os.process_exec(
		{command = {"spirv-val", "--target-env", "vulkan1.3", "--scalar-block-layout", out}},
		context.temp_allocator,
	)
	os.remove(out)
	testing.expectf(t, err == nil && state.exit_code == 0, "%s: %s%s", name, stdout, stderr, loc = loc)
}

@(private = "file")
spirv_has_op :: proc(words: []u32, target_op: u16) -> bool {
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == target_op {
			return true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return false
}

@(private = "file")
spirv_has_cap :: proc(words: []u32, target_cap: u32) -> bool {
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 17 && wc >= 2 && words[i + 1] == target_cap {
			return true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return false
}

@(private = "file")
spirv_has_decor :: proc(words: []u32, target_decor: u32) -> bool {
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if (op == 71 && wc >= 3 && words[i + 2] == target_decor) ||
		   (op == 72 && wc >= 4 && words[i + 3] == target_decor) {
			return true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return false
}

@(private = "file")
find_push_field :: proc(m: ^Module, name: string) -> (Push_Field_Info, bool) {
	for f in m.push.fields {
		if f.name == name {
			return f, true
		}
	}
	return {}, false
}

@(private = "file")
find_struct :: proc(m: ^Module, name: string) -> (Buffer_Struct_Info, bool) {
	for s in m.structs {
		if s.name == name {
			return s, true
		}
	}
	return {}, false
}

@(test)
test_oplat_layout_oracle :: proc(t: ^testing.T) {
	// Case 1: All scalar & vector types + arrays in <= 128 B
	ScalarVecPush :: struct {
		f:  f32,
		i:  i32,
		u:  u32,
		v2: [2]f32,
		v3: [3]f32,
		v4: [4]f32,
		iv: [2]i32,
		uv: [3]u32,
		fa: [3]f32,
	}
	src1 := `#version 300 es
precision highp float;
push ScalarVecPush {
	float f;
	int i;
	uint u;
	vec2 v2;
	vec3 v3;
	vec4 v4;
	ivec2 iv;
	uvec3 uv;
	float fa[3];
} p;
out vec4 color;
void main() {
	color = vec4(p.f + float(p.i) + float(p.u), p.v2.x + p.v3.y, p.v4.z + float(p.iv.x), float(p.uv.z) + p.fa[2]);
}`
	m1, errs1, ok1 := compile(src1, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(m1)
	testing.expectf(t, ok1, "ScalarVecPush: %s", format_errors(errs1, context.temp_allocator))
	if ok1 {
		testing.expect_value(t, m1.layout, Layout.Oplat)
		testing.expect_value(t, m1.push.name, "ScalarVecPush")
		testing.expect_value(t, m1.push.size, size_of(ScalarVecPush))
		testing.expect_value(t, m1.push.align, align_of(ScalarVecPush))
		want_offsets := [?]struct {
			name:   string,
			offset: int,
			size:   int,
			kind:   Push_Field_Kind,
		}{
			{"f", int(offset_of(ScalarVecPush, f)), size_of(f32), .Value},
			{"i", int(offset_of(ScalarVecPush, i)), size_of(i32), .Value},
			{"u", int(offset_of(ScalarVecPush, u)), size_of(u32), .Value},
			{"v2", int(offset_of(ScalarVecPush, v2)), size_of([2]f32), .Value},
			{"v3", int(offset_of(ScalarVecPush, v3)), size_of([3]f32), .Value},
			{"v4", int(offset_of(ScalarVecPush, v4)), size_of([4]f32), .Value},
			{"iv", int(offset_of(ScalarVecPush, iv)), size_of([2]i32), .Value},
			{"uv", int(offset_of(ScalarVecPush, uv)), size_of([3]u32), .Value},
			{"fa", int(offset_of(ScalarVecPush, fa)), size_of([3]f32), .Value},
		}
		testing.expect_value(t, len(m1.push.fields), len(want_offsets))
		for w in want_offsets {
			pf, found := find_push_field(m1, w.name)
			testing.expectf(t, found, "missing field %s", w.name)
			testing.expect_value(t, pf.offset, w.offset)
			testing.expect_value(t, pf.size, w.size)
			testing.expect_value(t, pf.kind, w.kind)
		}
		asserts := format_odin_asserts(m1, context.temp_allocator)
		testing.expectf(t, strings.contains(asserts, fmt.tprintf("#assert(size_of(ScalarVecPush) == %d)", size_of(ScalarVecPush))), "%s", asserts)
		testing.expectf(t, strings.contains(asserts, fmt.tprintf("#assert(align_of(ScalarVecPush) == %d)", align_of(ScalarVecPush))), "%s", asserts)
		testing.expectf(t, strings.contains(asserts, fmt.tprintf("#assert(offset_of(ScalarVecPush, uv) == %d)", int(offset_of(ScalarVecPush, uv)))), "%s", asserts)
		// MSL must use packed_ types for 2/3/4 vectors and static_asserts.
		testing.expectf(t, strings.contains(m1.msl, "constant ok_ScalarVecPush&"), "%s", m1.msl)
		testing.expectf(t, strings.contains(m1.msl, "[[buffer(0)]]"), "%s", m1.msl)
		testing.expectf(t, strings.contains(m1.msl, "packed_float3"), "%s", m1.msl)
		testing.expectf(t, strings.contains(m1.msl, "packed_int2"), "%s", m1.msl)
		testing.expectf(t, strings.contains(m1.msl, "packed_uint3"), "%s", m1.msl)
		testing.expectf(t, strings.contains(m1.msl, "static_assert(sizeof(ok_ScalarVecPush)"), "%s", m1.msl)
	}

	// Case 2: All 5 alignment/padding edge cases + exact Odin oracle checks.
	// 2a: vec3 + float -> 16 B, align 4 (no padding)
	Vec3Float :: struct {
		a: [3]f32,
		b: f32,
	}
	// 2b: float + mat4 -> 80 B, align 16 (12 bytes pad before mat4)
	FloatMat4 :: struct {
		a: f32,
		m: matrix[4, 4]f32,
	}
	// 2c: float + mat2 -> 24 B, align 8 (4 bytes pad before mat2!)
	FloatMat2 :: struct {
		a: f32,
		m: matrix[2, 2]f32,
	}
	// 2d: vec2 + mat3 + float -> 48 B, align 4 (mat3 size 36, col stride 12)
	Vec2Mat3Float :: struct {
		a: [2]f32,
		m: matrix[3, 3]f32,
		b: f32,
	}
	// 2e: mat4 + float -> 80 B, align 16 (12 bytes tail padding!)
	Mat4FloatTail :: struct {
		m: matrix[4, 4]f32,
		a: f32,
	}
	// 2f: Nested struct with tail rounding (`S2` must round up from 68 to 80 before `c`).
	S2 :: struct {
		m: matrix[4, 4]f32,
		a: f32,
	}
	NestedRound :: struct {
		s: S2,
		c: [4]f32,
	}
	// 2g: Nested struct array + packed mat3 in MSL
	Sub :: struct {
		v: [3]f32,
		m: matrix[2, 2]f32,
	}
	SubArrayPush :: struct {
		x:  f32,
		s:  [2]Sub,
		m3: matrix[3, 3]f32,
	}
	// 2h: Exact 128 B boundary
	Exact128 :: struct {
		m:  matrix[4, 4]f32,
		v:  [4]f32,
		m3: matrix[3, 3]f32,
		a:  [3]f32,
	}

	Edge_Case :: struct {
		name:     string,
		src:      string,
		want_sz:  int,
		want_al:  int,
		offs:     []int,
		want_msl: []string,
	}
	edges := [?]Edge_Case{
		{
			"Vec3Float",
			`#version 300 es
precision highp float;
push Vec3Float { vec3 a; float b; } u;
out vec4 c; void main() { c = vec4(u.a, u.b); }`,
			size_of(Vec3Float), align_of(Vec3Float),
			{int(offset_of(Vec3Float, a)), int(offset_of(Vec3Float, b))},
			{"packed_float3"},
		},
		{
			"FloatMat4",
			`#version 300 es
precision highp float;
push FloatMat4 { float a; mat4 m; } u;
out vec4 c; void main() { c = u.m * vec4(u.a); }`,
			size_of(FloatMat4), align_of(FloatMat4),
			{int(offset_of(FloatMat4, a)), int(offset_of(FloatMat4, m))},
			{"_pad0", "float4x4"},
		},
		{
			"FloatMat2",
			`#version 300 es
precision highp float;
push FloatMat2 { float a; mat2 m; } u;
out vec4 c; void main() { c = vec4(u.m * vec2(u.a), 0.0, 1.0); }`,
			size_of(FloatMat2), align_of(FloatMat2),
			{int(offset_of(FloatMat2, a)), int(offset_of(FloatMat2, m))},
			{"_pad0", "float2x2", "alignof(ok_FloatMat2) == 8"},
		},
		{
			"Vec2Mat3Float",
			`#version 300 es
precision highp float;
push Vec2Mat3Float { vec2 a; mat3 m; float b; } u;
out vec4 c; void main() { c = vec4(u.m * vec3(u.a, u.b), 1.0); }`,
			size_of(Vec2Mat3Float), align_of(Vec2Mat3Float),
			{int(offset_of(Vec2Mat3Float, a)), int(offset_of(Vec2Mat3Float, m)), int(offset_of(Vec2Mat3Float, b))},
			{"packed_float3 ok_m[3];", "oksl_unpack_mat3", "return float3x3(float3(m[0]), float3(m[1]), float3(m[2]));"},
		},
		{
			"Mat4FloatTail",
			`#version 300 es
precision highp float;
push Mat4FloatTail { mat4 m; float a; } u;
out vec4 c; void main() { c = u.m * vec4(u.a); }`,
			size_of(Mat4FloatTail), align_of(Mat4FloatTail),
			{int(offset_of(Mat4FloatTail, m)), int(offset_of(Mat4FloatTail, a))},
			{"sizeof(ok_Mat4FloatTail) == 80", "char _pad0[12];"},
		},
		{
			"NestedRound",
			`#version 300 es
precision highp float;
struct S2 { mat4 m; float a; };
push NestedRound { S2 s; vec4 c; } u;
out vec4 o; void main() { o = u.s.m * u.c + vec4(u.s.a); }`,
			size_of(NestedRound), align_of(NestedRound),
			{int(offset_of(NestedRound, s)), int(offset_of(NestedRound, c))},
			{"oksl_push_S2", "sizeof(oksl_push_S2) == 80", "__builtin_offsetof(ok_NestedRound, ok_c) == 80"},
		},
		{
			"SubArrayPush",
			`#version 300 es
precision highp float;
struct Sub { vec3 v; mat2 m; };
push SubArrayPush { float x; Sub s[2]; mat3 m3; } u;
out vec4 o; void main() { o = vec4(u.m3 * (u.s[1].v + vec3(u.s[0].m[0], u.x)), 1.0); }`,
			size_of(SubArrayPush), align_of(SubArrayPush),
			{int(offset_of(SubArrayPush, x)), int(offset_of(SubArrayPush, s)), int(offset_of(SubArrayPush, m3))},
			{"oksl_push_Sub", "oksl_unpack_mat3", "packed_float3"},
		},
		{
			"Exact128",
			`#version 300 es
precision highp float;
push Exact128 { mat4 m; vec4 v; mat3 m3; float a[3]; } u;
out vec4 o; void main() { o = u.m * u.v + vec4(u.m3 * vec3(u.a[0], u.a[1], u.a[2]), 1.0); }`,
			size_of(Exact128), align_of(Exact128),
			{int(offset_of(Exact128, m)), int(offset_of(Exact128, v)), int(offset_of(Exact128, m3)), int(offset_of(Exact128, a))},
			{"sizeof(ok_Exact128) == 128"},
		},
	}

	for ec in edges {
		m, errs, ok := compile(ec.src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
		testing.expectf(t, ok, "%s: %s", ec.name, format_errors(errs, context.temp_allocator))
		if ok {
			testing.expect_value(t, m.push.size, ec.want_sz)
			testing.expect_value(t, m.push.align, ec.want_al)
			testing.expect_value(t, len(m.push.fields), len(ec.offs))
			for i in 0 ..< min(len(m.push.fields), len(ec.offs)) {
				testing.expectf(t, m.push.fields[i].offset == ec.offs[i], "%s field %d: got %d want %d", ec.name, i, m.push.fields[i].offset, ec.offs[i])
			}
			for sub in ec.want_msl {
				testing.expectf(t, strings.contains(m.msl, sub), "%s msl missing %q:\n%s", ec.name, sub, m.msl)
			}
			if ec.name == "NestedRound" {
				st, found := find_struct(m, "S2")
				testing.expect(t, found)
				testing.expect_value(t, st.size, size_of(S2))
				testing.expect_value(t, st.align, align_of(S2))
				testing.expect_value(t, st.fields[0].offset, int(offset_of(S2, m)))
				testing.expect_value(t, st.fields[1].offset, int(offset_of(S2, a)))
			}
			if ec.name == "SubArrayPush" {
				st, found := find_struct(m, "Sub")
				testing.expect(t, found)
				testing.expect_value(t, st.size, size_of(Sub))
				testing.expect_value(t, st.align, align_of(Sub))
				testing.expect_value(t, st.fields[0].offset, int(offset_of(Sub, v)))
				testing.expect_value(t, st.fields[1].offset, int(offset_of(Sub, m)))
			}
		}
		destroy(m)
	}

	// MSL push struct must carry the `ok_` prefix so names like `constant` or `half` never collide.
	kw_src := `#version 300 es
precision highp float;
push constant { float x; } u;
out vec4 c; void main() { c = vec4(u.x); }`
	mk, kerrs, kok := compile(kw_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, kok, "keyword block: %s", format_errors(kerrs, context.temp_allocator))
	if kok {
		testing.expect_value(t, mk.push.name, "constant")
		testing.expectf(t, strings.contains(mk.msl, "struct ok_constant {"), "%s", mk.msl)
		testing.expectf(t, strings.contains(mk.msl, "constant ok_constant&"), "%s", mk.msl)
		testing.expectf(t, !strings.contains(mk.msl, "struct constant {"), "%s", mk.msl)
	}
	destroy(mk)
}

@(test)
test_oplat_diagnostics :: proc(t: ^testing.T) {
	Err_Case :: struct {
		name:    string,
		src:     string,
		opts:    Options,
		want:    Error_Code,
		want_ok: bool,
	}
	cases := [?]Err_Case{
		{
			"duplicate push block",
			`#version 300 es
precision highp float;
push A { float a; } a;
push B { float b; } b;
out vec4 c; void main() { c = vec4(a.a + b.b); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Duplicate, false,
		},
		{
			"push under Sdl_Gpu",
			`#version 300 es
precision highp float;
push A { float a; } a;
out vec4 c; void main() { c = vec4(a.a); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu},
			.Push_Layout, false,
		},
		{
			"push under SkSL",
			`push A { float a; } a;
half4 main(float2 p) { return half4(a.a); }`,
			{profile = .Sksl, stage = .Fragment, layout = .Oplat},
			.Push_Profile, false,
		},
		{
			"push mixed with uniform",
			`#version 300 es
precision highp float;
push A { float a; } a;
uniform float b;
out vec4 c; void main() { c = vec4(a.a + b); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Mixed_Decl, false,
		},
		{
			"push mixed with buffer",
			`#version 310 es
precision highp float;
push A { float a; } a;
layout(std430, binding = 0) readonly buffer B { float b[]; };
out vec4 c; void main() { c = vec4(a.a + b[0]); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Mixed_Decl, false,
		},
		{
			"push mixed with sampler2D",
			`#version 300 es
precision highp float;
push A { vec2 uv; } a;
uniform sampler2D tex;
out vec4 c; void main() { c = texture(tex, a.uv); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Mixed_Decl, false,
		},
		{
			"push mixed with image2D",
			`#version 310 es
layout(local_size_x = 1) in;
push A { uint n; } a;
layout(rgba8, binding = 0) writeonly uniform image2D img;
void main() { imageStore(img, ivec2(0), vec4(float(a.n))); }`,
			{profile = .Glsl, stage = .Compute, layout = .Oplat},
			.Push_Mixed_Decl, false,
		},
		{
			"empty push block",
			`#version 300 es
precision highp float;
push Empty { };
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Empty, false,
		},
		{
			"contract 144 B > 128 B",
			`#version 300 es
precision highp float;
push Over128 {
	mat4 view_proj;
	vec4 tint;
	uint count;
	vec3 dir;
	float time;
	mat3 rot;
} u;
out vec4 c; void main() { c = u.view_proj * u.tint + vec4(u.rot * u.dir, u.time + float(u.count)); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Too_Large, false,
		},
		{
			"bool direct field",
			`#version 300 es
precision highp float;
push P { bool flag; } u;
out vec4 c; void main() { c = vec4(u.flag ? 1.0 : 0.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Bool, false,
		},
		{
			"bvec2 field",
			`#version 300 es
precision highp float;
push P { bvec2 flags; } u;
out vec4 c; void main() { c = vec4(u.flags.x ? 1.0 : 0.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Bool, false,
		},
		{
			"nested bool inside struct array",
			`#version 300 es
precision highp float;
struct S { bool bad[2]; };
push P { S s; } u;
out vec4 c; void main() { c = vec4(u.s.bad[0] ? 1.0 : 0.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Bool, false,
		},
		{
			"non-square matrix",
			`#version 300 es
precision highp float;
push P { mat2x3 m; } u;
out vec4 c; void main() { c = vec4(u.m * vec2(1.0), 1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Matrix_Shape, false,
		},
		{
			"non-square matrix array",
			`#version 300 es
precision highp float;
push P { mat2x3 m[2]; } u;
out vec4 c; void main() { c = vec4(u.m[0][0], 0.0, 1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Matrix_Shape, false,
		},
		{
			"write to push field",
			`#version 300 es
precision highp float;
push P { float x; } u;
out vec4 c; void main() { u.x = 1.0; c = vec4(u.x); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Read_Only, false,
		},
		{
			"out parameter push field",
			`#version 300 es
precision highp float;
push P { float x; } u;
void mut(out float v) { v = 1.0; }
out vec4 c; void main() { mut(u.x); c = vec4(u.x); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Read_Only, false,
		},
		{
			"bare push instance expr",
			`#version 300 es
precision highp float;
push P { float x; } u;
out vec4 c; void main() { float v = float(u); c = vec4(v); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Block_Use, false,
		},
		{
			"pointer field",
			`#version 300 es
precision highp float;
push P { float* ptr; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Readonly, false,
		},
		{
			"itexture2D handle field",
			`#version 300 es
precision highp float;
push P { itexture2D tex; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Unsupported_Field, false,
		},
		{
			"utexture2D handle field",
			`#version 300 es
precision highp float;
push P { utexture2D tex; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Unsupported_Field, false,
		},
		{
			"image2D handle field",
			`#version 300 es
precision highp float;
push P { image2D im; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Compute_Only, false,
		},
		{
			"loose uniform without push in GLSL",
			`#version 300 es
precision highp float;
uniform float a;
out vec4 c; void main() { c = vec4(a); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			{}, true,
		},
		{
			"sampler2D without push in GLSL fixed rule",
			`#version 300 es
precision highp float;
uniform sampler2D tex;
out vec4 c; void main() { c = texture(tex, vec2(0.5)); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			{}, true,
		},
		{
			"unsupported image2D without push in GLSL",
			`#version 310 es
layout(local_size_x = 1) in;
layout(rgba8) readonly uniform image2D img;
void main() { vec4 v = imageLoad(img, ivec2(0)); }`,
			{profile = .Glsl, stage = .Compute, layout = .Oplat},
			.Oplat_Unsupported_Resource, false,
		},
		{
			"SkSL with uniform under Oplat",
			`uniform float4 tint;
half4 main(float2 p) { return half4(tint); }`,
			{profile = .Sksl, stage = .Fragment, layout = .Oplat},
			{}, true,
		},
		{
			"Shadertoy with iTime/uniform under Oplat",
			`void mainImage(out vec4 c, in vec2 p) { c = vec4(sin(iTime), 0.0, 0.0, 1.0); }`,
			{profile = .Shadertoy, stage = .Fragment, layout = .Oplat},
			{}, true,
		},
		{
			"vertex input under Oplat rejected",
			`#version 300 es
in vec3 pos;
void main() { gl_Position = vec4(pos, 1.0); }`,
			{profile = .Glsl, stage = .Vertex, layout = .Oplat},
			.Oplat_Vertex_Input, false,
		},
		{
			"vertex prelude used input under Oplat rejected",
			`#version 300 es
void main() { gl_Position = vec4(pre_pos, 1.0); }`,
			{profile = .Glsl, stage = .Vertex, layout = .Oplat, prelude = "in vec3 pre_pos;\n"},
			.Oplat_Vertex_Input, false,
		},
		{
			"vertex prelude unused input under Oplat succeeds",
			`#version 300 es
void main() { gl_Position = vec4(float(gl_VertexID), 0.0, 0.0, 1.0); }`,
			{profile = .Glsl, stage = .Vertex, layout = .Oplat, prelude = "in vec3 pre_pos;\n"},
			.None, true,
		},
		{
			"fragment input under Oplat succeeds",
			`#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 c; void main() { c = vec4(v_uv, 0.0, 1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.None, true,
		},
		{
			"taps under Oplat rejected",
			`#version 300 es
void main() { gl_Position = vec4(0.0); }`,
			{profile = .Glsl, stage = .Vertex, layout = .Oplat, prelude = "out vec4 openClip;\n", taps = []Tap{{position = "openClip"}}},
			.Oplat_Taps, false,
		},
		{
			"prelude used uniform mixed with push rejected",
			`#version 300 es
precision highp float;
push P { float x; } u;
out vec4 c; void main() { c = vec4(u.x + used_pre); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat, prelude = "uniform float used_pre;\n"},
			.Push_Mixed_Decl, false,
		},
		{
			"GLSL with no push and no uniforms succeeds",
			`#version 300 es
precision highp float;
out vec4 c; void main() { c = vec4(0.25, 0.5, 0.75, 1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.None, true,
		},
	}

	for tc in cases {
		m, errs, ok := compile(tc.src, tc.opts)
		if tc.want_ok {
			testing.expectf(t, ok, "%s: expected ok, got %s", tc.name, format_errors(errs, context.temp_allocator))
			if ok {
				if m.push.name == "Oksl_Push" {
					if tc.opts.profile == .Shadertoy {
						testing.expect_value(t, m.push.size, 40)
						testing.expect_value(t, len(m.push.fields), 9)
					} else if len(m.program.oplat_channels) > 0 {
						testing.expect_value(t, m.push.size, 16)
						testing.expect_value(t, len(m.push.fields), 3)
					} else {
						testing.expect_value(t, m.push.size, 8)
						testing.expect_value(t, len(m.push.fields), 1)
					}
				} else {
					testing.expect_value(t, m.push.size, 0)
					testing.expect_value(t, len(m.push.fields), 0)
				}
			}
		} else {
			testing.expectf(t, !ok && has_error_code(errs, tc.want), "%s: want %v, got ok=%v errs=%s", tc.name, tc.want, ok, format_errors(errs, context.temp_allocator))
		}
		destroy(m)
	}

	// Prelude with an unused uniform does not block a push block.
	m_pre, errs_pre, ok_pre := compile(
		`#version 300 es
precision highp float;
push P { float x; } u;
out vec4 c; void main() { c = vec4(u.x); }`,
		{profile = .Glsl, stage = .Fragment, layout = .Oplat, prelude = "uniform float unused_pre;\n"},
	)
	testing.expectf(t, ok_pre, "unused prelude uniform: %s", format_errors(errs_pre, context.temp_allocator))
	if ok_pre {
		testing.expect_value(t, m_pre.push.size, 4)
	}
	destroy(m_pre)
}

@(test)
test_oplat_pipeline :: proc(t: ^testing.T) {
	// Valid pipeline: matching push block with different instance names (`vp` vs `fp`)
	// and different unused helper structs.
	vs_ok := `#version 300 es
struct UnusedV { float z; };
struct Sub { vec3 v; mat2 m; };
push Frame { mat4 mvp; Sub sub; float t; } vp;
void main() {
	vec3 pos = vec3(float(gl_VertexID), 0.0, 1.0);
	gl_Position = vp.mvp * vec4(pos + vp.sub.v * vp.t + vec3(vp.sub.m[0], 0.0), 1.0);
}`
	fs_ok := `#version 300 es
precision highp float;
struct UnusedF { int k; };
struct Sub { vec3 v; mat2 m; };
push Frame { mat4 mvp; Sub sub; float t; } fp;
out vec4 col;
void main() { col = vec4(fp.sub.v, fp.t) + fp.mvp[3]; }`
	p_ok, errs_ok, ok := compile_pipeline({vertex = vs_ok, fragment = fs_ok}, {layout = .Oplat})
	testing.expectf(t, ok, "matching pipeline failed: %s", format_errors(errs_ok, context.temp_allocator))
	if ok {
		testing.expect_value(t, p_ok.vertex.push.size, p_ok.fragment.push.size)
		testing.expect_value(t, len(p_ok.vertex.push.fields), 3)
		testing.expect_value(t, p_ok.vertex.push.name, "Frame")
		expect_spirv_v13(t, "pipeline.vertex", p_ok.vertex.spirv)
		expect_spirv_v13(t, "pipeline.fragment", p_ok.fragment.spirv)
	}
	destroy_pipeline(p_ok)

	// Valid pipeline: neither stage declares push block or uniforms.
	vs_nopush := `#version 300 es
void main() { gl_Position = vec4(float(gl_VertexID), 0.0, 0.0, 1.0); }`
	fs_nopush := `#version 300 es
precision highp float;
out vec4 col; void main() { col = vec4(1.0); }`
	p_np, errs_np, ok_np := compile_pipeline({vertex = vs_nopush, fragment = fs_nopush}, {layout = .Oplat})
	testing.expectf(t, ok_np, "nopush pipeline failed: %s", format_errors(errs_np, context.temp_allocator))
	destroy_pipeline(p_np)

	// Taps in compile_pipeline are rejected under .Oplat.
	p_tap, errs_tap, ok_tap := compile_pipeline(
		{vertex = vs_nopush, fragment = fs_nopush, vertex_prelude = "out vec4 openClip;\n"},
		{layout = .Oplat, taps = []Tap{{position = "openClip"}}},
	)
	testing.expectf(t, !ok_tap && has_error_code(errs_tap, .Oplat_Taps), "pipeline taps: got ok=%v errs=%s", ok_tap, format_errors(errs_tap, context.temp_allocator))
	destroy_pipeline(p_tap)

	Mismatch :: struct {
		name: string,
		vs:   string,
		fs:   string,
		want: Error_Code,
	}
	vs_frame := `#version 300 es
push Frame { float a; vec2 b; } u;
void main() { gl_Position = vec4(float(gl_VertexID), u.b, u.a); }`
	fs_frame := `#version 300 es
precision highp float;
push Frame { float a; vec2 b; } u;
out vec4 col; void main() { col = vec4(u.b, u.a, 1.0); }`

	mismatches := [?]Mismatch{
		{"vs has push, fs missing", vs_frame, fs_nopush, .Push_Stage_Missing},
		{"vs missing, fs has push", vs_nopush, fs_frame, .Push_Stage_Missing},
		{
			"name mismatch",
			vs_frame,
			`#version 300 es
precision highp float;
push Other { float a; vec2 b; } u;
out vec4 col; void main() { col = vec4(u.b, u.a, 1.0); }`,
			.Push_Stage_Name,
		},
		{
			"count mismatch",
			vs_frame,
			`#version 300 es
precision highp float;
push Frame { float a; } u;
out vec4 col; void main() { col = vec4(u.a); }`,
			.Push_Stage_Count,
		},
		{
			"field name mismatch",
			vs_frame,
			`#version 300 es
precision highp float;
push Frame { float a; vec2 c; } u;
out vec4 col; void main() { col = vec4(u.c, u.a, 1.0); }`,
			.Push_Stage_Field_Name,
		},
		{
			"field type mismatch",
			vs_frame,
			`#version 300 es
precision highp float;
push Frame { float a; vec3 b; } u;
out vec4 col; void main() { col = vec4(u.b, u.a); }`,
			.Push_Stage_Field_Type,
		},
		{
			"field offset mismatch via struct internals",
			`#version 300 es
struct S { float a; float b; };
push Frame { S s; float tail; } u;
void main() { gl_Position = vec4(float(gl_VertexID), u.s.a, u.s.b, u.tail); }`,
			`#version 300 es
precision highp float;
struct S { float a; vec2 b; };
push Frame { S s; float tail; } u;
out vec4 col; void main() { col = vec4(u.s.a, u.s.b, u.tail); }`,
			.Push_Stage_Field_Offset,
		},
	}

	for mm in mismatches {
		p, errs, pok := compile_pipeline({vertex = mm.vs, fragment = mm.fs}, {layout = .Oplat})
		testing.expectf(t, !pok && has_error_code(errs, mm.want), "%s: want %v, got ok=%v errs=%s", mm.name, mm.want, pok, format_errors(errs, context.temp_allocator))
		destroy_pipeline(p)
	}
}

@(private = "file")
spirv_has_mem_model :: proc(words: []u32, addr, mem: u32) -> bool {
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 14 && wc >= 3 && words[i + 1] == addr && words[i + 2] == mem {
			return true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return false
}

@(private = "file")
spirv_descriptor_info :: proc(words: []u32) -> (sets: bit_set[0 ..< 8], bindings: bit_set[0 ..< 8], b0_vars: int) {
	set_map := make(map[u32]u32, allocator = context.temp_allocator)
	bind_map := make(map[u32]u32, allocator = context.temp_allocator)
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 71 && wc >= 4 {
			target, dec, val := words[i + 1], words[i + 2], words[i + 3]
			if dec == 34 {
				set_map[target] = val
			} else if dec == 33 {
				bind_map[target] = val
			}
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	i = 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 59 && wc >= 4 {
			id := words[i + 2]
			s, sok := set_map[id]
			b, bok := bind_map[id]
			if sok && s < 8 {
				sets += {int(s)}
			}
			if bok && b < 8 {
				bindings += {int(b)}
				if b == 0 {
					b0_vars += 1
				}
			}
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return
}

@(private = "file")
spirv_has_mask_ffff :: proc(words: []u32) -> bool {
	c_ids := make(map[u32]bool, allocator = context.temp_allocator)
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 43 && wc == 4 && words[i + 3] == 0xFFFF {
			c_ids[words[i + 2]] = true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	i = 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if op == 199 && wc == 5 && (words[i + 3] in c_ids || words[i + 4] in c_ids) {
			return true
		}
		if wc <= 0 {
			break
		}
		i += wc
	}
	return false
}

// Checks that every OpLoad through a PhysicalStorageBuffer pointer carries Aligned 4.
@(private = "file")
spirv_psb_loads_aligned :: proc(words: []u32) -> (psb_loads: int, all_aligned: bool) {
	psb_ptr_types := make(map[u32]bool, context.temp_allocator)
	psb_ptrs := make(map[u32]bool, context.temp_allocator)
	all_aligned = true
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if wc <= 0 {
			break
		}
		switch op {
		case 32: // OpTypePointer id sc base
			if wc >= 4 && words[i + 2] == SC_PHYSICAL_STORAGE_BUFFER {
				psb_ptr_types[words[i + 1]] = true
			}
		case 65: // OpAccessChain rtype rid base ...
			if wc >= 4 && psb_ptr_types[words[i + 1]] {
				psb_ptrs[words[i + 2]] = true
			}
		case 61: // OpLoad rtype rid ptr [mem [align]]
			if wc >= 4 && psb_ptrs[words[i + 3]] {
				psb_loads += 1
				if wc < 6 || words[i + 4] != MEM_ALIGNED || words[i + 5] != 4 {
					all_aligned = false
				}
			}
		}
		i += wc
	}
	return
}

@(test)
test_oplat_spirv_val :: proc(t: ^testing.T) {
	// Fragment with discard (must emit SPIR-V 1.6 + OpTerminateInvocation, no OpDemote/OpKill/DescriptorSet).
	frag_discard := `#version 300 es
precision highp float;
push FragPush { mat4 mvp; vec3 light; mat2 rot; float cut; uint mode; } fp;
in vec3 v_pos;
out vec4 frag_col;
float helper_fn(float v) { return v * fp.cut + float(fp.mode); }
void main() {
	if (v_pos.x < fp.cut) discard;
	vec2 r = fp.rot * v_pos.xy;
	frag_col = fp.mvp * vec4(r, helper_fn(fp.light.x), 1.0);
}`
	// Fragment discarding from helpers inside loops and conditions (terminates in both SPIR-V and MSL).
	frag_discard_func_loop := `#version 300 es
precision highp float;
push LoopPush { int iters; float cut; } lp;
in vec2 v_uv;
out vec4 frag_col;
void maybe_discard(int i) {
	if (i == 0 && v_uv.x < lp.cut) {
		discard;
	}
}
bool check_discard(float v) {
	if (v < 0.0) {
		discard;
	}
	return v > 0.5;
}
void main() {
	float acc = 0.0;
	for (int i = 0; i < lp.iters; i++) {
		maybe_discard(i);
		if (check_discard(v_uv.y)) {
			acc += 0.25;
		}
	}
	frag_col = vec4(acc, v_uv, 1.0);
}`
	// Fragment with module-level private global and struct/array fields (without exceeding 128 B).
	frag_global := `#version 300 es
precision highp float;
struct Item { vec3 p; mat3 m; };
push P { Item items[2]; vec4 tint; } u;
float g_acc = 1.5;
out vec4 col;
void main() {
	g_acc += u.tint.x;
	col = vec4(u.items[1].m * u.items[0].p + g_acc, u.tint.w);
}`
	// Compute shader with shared memory + push block (no buffers/descriptors).
	comp_shared := `#version 310 es
layout(local_size_x = 4, local_size_y = 1) in;
push CompPush { uint base; ivec2 ofs; mat3 xform; } cp;
shared vec4 scratch[4];
void main() {
	uint i = gl_LocalInvocationID.x;
	scratch[i] = vec4(cp.xform * vec3(float(cp.base + i), float(cp.ofs.x), float(cp.ofs.y)), 1.0);
	barrier();
	vec4 r = scratch[i ^ 1u];
	if (r.x < -1000.0) { scratch[i] = r; }
}`

	// Pointer-bearing vertex, fragment, compute, and fixed-rule modules.
	ptr_vert := `#version 300 es
struct Vertex { vec3 pos; vec2 uv; };
push Draw { mat4 view_proj; readonly Vertex* verts; vec4 tint; } draw;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = draw.verts[gl_VertexID];
	gl_Position = draw.view_proj * vec4(v.pos, 1.0);
	v_uv = v.uv;
}`
	ptr_frag := `#version 300 es
precision highp float;
struct Mat { vec3 col; float alpha; };
push FragPtr { readonly Mat* mats; uint idx; } fp;
out vec4 col;
void main() {
	Mat m = fp.mats[fp.idx];
	col = vec4(m.col, m.alpha);
}`
	ptr_comp := `#version 310 es
layout(local_size_x = 4) in;
struct Item { vec3 v; float s[2]; };
push CompPtr { readonly Item* items; uint count; } cp;
shared vec4 out_v;
void main() {
	uint i = gl_LocalInvocationID.x;
	if (i < cp.count) {
		Item it = cp.items[i];
		out_v = vec4(it.v + it.s[0], it.s[1]);
	}
}`
	fixed_st := `uniform float uScale;
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = p / iResolution.xy;
	c = vec4(uv * uScale, iTime, 1.0);
}`
	tex_frag := `#version 300 es
precision highp float;
push TexPush {
	texture2D tex;
	texture2DArray arr;
	sampler smp;
	float layer;
} tp;
in vec2 v_uv;
out vec4 col;
vec4 sample_helper(texture2D t, sampler s, vec2 uv) {
	return texture(t, s, uv) + textureLod(t, s, uv, 0.5) + textureGrad(t, s, uv, dFdx(uv), dFdy(uv));
}
void main() {
	ivec2 sz2 = textureSize(tp.tex, 0);
	ivec3 sz3 = textureSize(tp.arr, 0);
	vec4 a = sample_helper(tp.tex, tp.smp, v_uv);
	vec4 b = texelFetch(tp.tex, ivec2(0, 0), 0);
	vec4 c = textureLod(tp.arr, tp.smp, vec3(v_uv, tp.layer), 0.0);
	vec4 d = texelFetch(tp.arr, ivec3(0, 0, int(tp.layer)), 0);
	col = a + b + c + d + vec4(float(sz2.x + sz3.z)) * 0.001;
}`
	tex_comp := `#version 310 es
layout(local_size_x = 2, local_size_y = 2) in;
push CompTex { texture2D tex; sampler smp; } ct;
shared vec4 out_px;
void main() {
	ivec2 sz = textureSize(ct.tex, 0);
	vec4 a = textureLod(ct.tex, ct.smp, vec2(0.5), 0.0);
	vec4 b = texelFetch(ct.tex, ivec2(0), 0);
	out_px = a + b + float(sz.x);
}`
	st_tex := `vec4 help_ch(sampler2D s, vec2 uv) { return texture(s, uv); }
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = p / iResolution.xy;
	c = help_ch(iChannel0, uv) + textureLod(iChannel2, uv, 0.0) + texelFetch(iChannel0, ivec2(p), 0) + vec4(float(textureSize(iChannel2, 0).x));
}`
	sk_tex := `uniform shader img;
half4 main(float2 p) { return img.eval(p); }`

	Spec :: struct {
		name:             string,
		src:              string,
		profile:          Profile,
		stage:            Stage,
		check_term:       bool,
		check_msl_term:   bool,
		expect_psb_ld:    bool,
		expect_tables:    bool,
		expect_alias_b0:  bool,
	}
	specs := [?]Spec{
		{"frag_discard", frag_discard, .Glsl, .Fragment, true, false, false, false, false},
		{"frag_discard_func_loop", frag_discard_func_loop, .Glsl, .Fragment, true, true, false, false, false},
		{"frag_global", frag_global, .Glsl, .Fragment, false, false, false, false, false},
		{"comp_shared", comp_shared, .Glsl, .Compute, false, false, false, false, false},
		{"ptr_vert", ptr_vert, .Glsl, .Vertex, false, false, true, false, false},
		{"ptr_frag", ptr_frag, .Glsl, .Fragment, false, false, true, false, false},
		{"ptr_comp", ptr_comp, .Glsl, .Compute, false, false, true, false, false},
		{"fixed_st", fixed_st, .Shadertoy, .Fragment, false, false, true, false, false},
		{"tex_frag", tex_frag, .Glsl, .Fragment, false, false, false, true, true},
		{"tex_comp", tex_comp, .Glsl, .Compute, false, false, false, true, false},
		{"st_tex", st_tex, .Shadertoy, .Fragment, false, false, true, true, false},
		{"sk_tex", sk_tex, .Sksl, .Fragment, false, false, true, true, false},
	}

	for sp in specs {
		m, errs, ok := compile(sp.src, {profile = sp.profile, stage = sp.stage, layout = .Oplat})
		testing.expectf(t, ok, "%s: %s", sp.name, format_errors(errs, context.temp_allocator))
		if ok {
			testing.expectf(t, len(m.spirv) >= 5 && m.spirv[1] == 0x00010600, "%s: spv version %08x", sp.name, m.spirv[1] if len(m.spirv) > 1 else 0)
			// Every .Oplat module declares PhysicalStorageBufferAddresses (5347) and PhysicalStorageBuffer64 GLSL450 (5348, 1).
			testing.expectf(t, spirv_has_cap(m.spirv, CAP_PSB_ADDR), "%s: missing PhysicalStorageBufferAddresses cap", sp.name)
			testing.expectf(t, spirv_has_mem_model(m.spirv, ADDR_MODEL_PSB64, 1), "%s: expected PhysicalStorageBuffer64 memory model", sp.name)
			psb_cnt, psb_ok := spirv_psb_loads_aligned(m.spirv)
			testing.expectf(t, psb_ok, "%s: PhysicalStorageBuffer OpLoad missing Aligned 4", sp.name)
			if sp.expect_psb_ld {
				testing.expectf(t, psb_cnt > 0, "%s: expected >= 1 PhysicalStorageBuffer OpLoad", sp.name)
			}
			// NonUniform capability/decoration (5300/5301) must never be emitted.
			testing.expectf(t, !spirv_has_cap(m.spirv, 5301) && !spirv_has_decor(m.spirv, 5300), "%s: unexpected NonUniform decoration/capability", sp.name)
			if sp.expect_tables {
				testing.expectf(t, spirv_has_cap(m.spirv, CAP_RUNTIME_DESCRIPTOR_ARRAY), "%s: missing RuntimeDescriptorArray cap", sp.name)
				testing.expectf(t, spirv_has_mask_ffff(m.spirv), "%s: missing & 0xFFFF handle index mask", sp.name)
				sets, bindings, b0_vars := spirv_descriptor_info(m.spirv)
				testing.expect_value(t, sets, bit_set[0 ..< 8]{0})
				testing.expect_value(t, bindings, bit_set[0 ..< 8]{0, 2})
				if sp.expect_alias_b0 {
					testing.expectf(t, b0_vars == 2, "%s: expected 2 aliased binding-0 image arrays, got %d", sp.name, b0_vars)
				}
			} else {
				// Non-sampling modules must emit no descriptor sets.
				testing.expectf(t, !spirv_has_decor(m.spirv, 34), "%s: unexpected DescriptorSet decoration", sp.name)
			}
			if sp.check_term {
				testing.expectf(t, spirv_has_op(m.spirv, 4416), "%s: missing OpTerminateInvocation", sp.name)
				testing.expectf(t, !spirv_has_cap(m.spirv, 5379), "%s: unexpected DemoteToHelperInvocation capability", sp.name)
				testing.expectf(t, !spirv_has_op(m.spirv, 5380), "%s: emitted OpDemoteToHelperInvocation instead of OpTerminateInvocation", sp.name)
				testing.expectf(t, !spirv_has_op(m.spirv, 252), "%s: emitted OpKill instead of OpTerminateInvocation", sp.name)
			}
			if sp.check_msl_term {
				testing.expectf(t, strings.contains(m.msl, "bool _discarded;"), "%s msl missing _discarded:\n%s", sp.name, m.msl)
				testing.expectf(t, strings.contains(m.msl, "discard_fragment(); return;"), "%s msl missing void helper return:\n%s", sp.name, m.msl)
				testing.expectf(t, strings.contains(m.msl, "discard_fragment(); return {};"), "%s msl missing value helper return:\n%s", sp.name, m.msl)
				testing.expectf(t, strings.contains(m.msl, "if (g._discarded) return;"), "%s msl missing helper entry/caller guard:\n%s", sp.name, m.msl)
				testing.expectf(t, strings.contains(m.msl, "if (g._discarded) return Oksl_Out{};"), "%s msl missing entry caller guard:\n%s", sp.name, m.msl)
			}
			expect_spirv_v13(t, sp.name, m.spirv)
		}
		destroy(m)
	}
}

@(test)
test_oplat_cpu_vm :: proc(t: ^testing.T) {
	// 1) Fragment shader reading nested struct + padded mat2 + mat3 + float[3] from Odin struct bytes.
	Sub :: struct {
		m: matrix[4, 4]f32,
		a: f32,
	}
	VM_Frag_Push :: struct {
		sub:  Sub,       // offset 0, size 80 (padded from 68!)
		tag:  f32,       // offset 80
		rot2: matrix[2, 2]f32, // offset 88 (align 8!)
		arr:  [3]f32,    // offset 104
		ivec: [2]i32,    // offset 116
		uval: u32,       // offset 124 (total 128 B!)
	}
	#assert(size_of(VM_Frag_Push) == 128)

	frag_src := `#version 300 es
precision highp float;
struct Sub { mat4 m; float a; };
push VM_Frag_Push {
	Sub sub;
	float tag;
	mat2 rot2;
	float arr[3];
	ivec2 ivec;
	uint uval;
} u;
out vec4 out_col;
void main() {
	vec4 v0 = u.sub.m * vec4(1.0, 2.0, -1.0, 1.0);
	vec2 r2 = u.rot2 * vec2(u.tag, u.arr[2]);
	out_col = vec4(v0.x + u.sub.a, r2.x + float(u.ivec.y), r2.y + u.arr[1], float(u.uval));
}`
	mf, errs_f, ok_f := compile(frag_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok_f, "vm frag compile: %s", format_errors(errs_f, context.temp_allocator))
	defer destroy(mf)
	if ok_f {
		testing.expect_value(t, mf.push.size, size_of(VM_Frag_Push))
		push_val := VM_Frag_Push{
			sub = {
				m = matrix[4, 4]f32{
					2, 0, 0, 1,
					0, 1, 0, 0,
					0, 0, 1, 0,
					0, 0, 0, 1,
				},
				a = 0.5,
			},
			tag = 3.0,
			rot2 = matrix[2, 2]f32{
				1, 2,
				-3, 4,
			},
			arr = {10, 20, 5},
			ivec = {-7, 9},
			uval = 42,
		}
		bytes := ([^]u8)(&push_val)[:size_of(VM_Frag_Push)]
		W, H :: 6, 4
		jit_out: [W * H][4]f32
		int_out: [W * H][4]f32
		scratch: Scratch
		defer scratch_destroy(&scratch)
		run_f32(&mf.program, bytes, W, H, jit_out[:], &scratch)
		expect_jit(t, &mf.program, "vm frag")
		saved_body, saved_init := mf.program.jit_body, mf.program.jit_init
		mf.program.jit_body, mf.program.jit_init = nil, nil
		run_f32(&mf.program, bytes, W, H, int_out[:], &scratch)
		mf.program.jit_body, mf.program.jit_init = saved_body, saved_init

		// Expected values:
		// v0 = push_val.sub.m * [1, 2, -1, 1] -> v0.x = 2*1 + 1 = 3.0; + a(0.5) = 3.5
		// r2 = push_val.rot2 * [3, 5] -> [1*3 + 2*5, -3*3 + 4*5] = [13, 11]
		// out = {3.5, 13 + 9 = 22, 11 + 20 = 31, 42}
		want := [4]f32{3.5, 22.0, 31.0, 42.0}
		for px in 0 ..< W * H {
			testing.expect_value(t, transmute([4]u32)jit_out[px], transmute([4]u32)int_out[px])
			testing.expect_value(t, transmute([4]u32)jit_out[px], transmute([4]u32)want)
		}
	}

	// 2) Vertex + Compute under .Oplat reading mat3 & vectors from Odin struct bytes (JIT vs interpreter).
	Mat3Push :: struct {
		bias: [2]f32,
		m3:   matrix[3, 3]f32,
		tail: f32,
	}
	vs_src := `#version 300 es
push Mat3Push { vec2 bias; mat3 m3; float tail; } u;
out vec3 v_out;
void main() {
	vec3 pos = vec3(float(gl_VertexID), float(gl_VertexID) * 0.5, 1.0);
	vec3 t = u.m3 * pos;
	v_out = t + vec3(u.bias, u.tail);
	gl_Position = vec4(t, 1.0);
}`
	mv, errs_v, ok_v := compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	testing.expectf(t, ok_v, "vm vert compile: %s", format_errors(errs_v, context.temp_allocator))
	defer destroy(mv)
	if ok_v {
		testing.expect_value(t, mv.push.size, size_of(Mat3Push))
		mp := Mat3Push{
			bias = {0.25, -0.5},
			m3 = matrix[3, 3]f32{
				2, 0, 1,
				0, 3, -1,
				1, 0, 4,
			},
			tail = 1.5,
		}
		bytes := ([^]u8)(&mp)[:size_of(Mat3Push)]
		N :: LANES + 2
		pos_j, pos_i: [N][4]f32
		rec := mv.varying_floats
		var_j := make([]f32, N * rec, context.temp_allocator)
		var_i := make([]f32, N * rec, context.temp_allocator)
		scratch: Scratch
		defer scratch_destroy(&scratch)
		run_vertex(&mv.program, bytes, nil, N, pos_j[:], var_j, &scratch)
		expect_jit(t, &mv.program, "vm vert")
		saved_body, saved_init := mv.program.jit_body, mv.program.jit_init
		mv.program.jit_body, mv.program.jit_init = nil, nil
		run_vertex(&mv.program, bytes, nil, N, pos_i[:], var_i, &scratch)
		mv.program.jit_body, mv.program.jit_init = saved_body, saved_init

		for i in 0 ..< N {
			testing.expect_value(t, transmute([4]u32)pos_j[i], transmute([4]u32)pos_i[i])
			pos_in := [3]f32{f32(i), f32(i) * 0.5, 1.0}
			exp_t := mp.m3 * pos_in
			testing.expect_value(t, pos_j[i], [4]f32{exp_t.x, exp_t.y, exp_t.z, 1.0})
			for k in 0 ..< rec {
				testing.expect_value(t, transmute(u32)var_j[i * rec + k], transmute(u32)var_i[i * rec + k])
			}
			testing.expect_value(t, [3]f32{var_j[i * rec], var_j[i * rec + 1], var_j[i * rec + 2]}, exp_t + {mp.bias.x, mp.bias.y, mp.tail})
		}
	}

	// 2b) Full 128 B All_Types fragment shader (dynamic struct array + packed vectors + mat2 + mat3).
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
	#assert(size_of(All_Types_Push) == 128)
	all_types_src := `#version 300 es
precision highp float;
struct All_Types_Inner { vec2 a; float b; };
push All_Types_Push {
	vec3 v3;
	mat2 m2;
	ivec2 iv;
	uvec3 uv;
	vec4 v4;
	mat3 m3;
	All_Types_Inner arr[2];
} p;
out vec4 out_color;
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
		out_color = vec4(q.x + float(p.iv.x) * 0.05 + p.v4.w * 0.2, q.y + float(p.iv.y) * 0.05 + p.v3.z * 0.2 + float(p.uv.x) * 0.05, p.v4.x + p.v4.y * 0.25 + float(p.uv.y + p.uv.z) * 0.04 + item.b * 0.2, 1.0);
	}
}`
	ma, errs_a, ok_a := compile(all_types_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok_a, "all_types frag compile: %s", format_errors(errs_a, context.temp_allocator))
	defer destroy(ma)
	if ok_a {
		testing.expect_value(t, ma.push.size, size_of(All_Types_Push))
		at := All_Types_Push{
			v3  = {0.35, 0.25, 0.45},
			m2  = matrix[2, 2]f32{0.8, 0.4, 0.3, 0.9},
			iv  = {2, 3},
			uv  = {1, 2, 3},
			v4  = {0.15, 0.35, 0.2, 0.5},
			m3  = matrix[3, 3]f32{0.12, 0.45, 0.78, 0.23, 0.56, 0.89, 0.34, 0.67, 0.91},
			arr = {{a = {0.2, 0.6}, b = 0.4}, {a = {0.7, 0.1}, b = 0.8}},
		}
		bytes := ([^]u8)(&at)[:size_of(All_Types_Push)]
		AW, AH :: 4, 4
		aj, ai: [AW * AH][4]f32
		scratch: Scratch
		defer scratch_destroy(&scratch)
		run_f32(&ma.program, bytes, AW, AH, aj[:], &scratch)
		expect_jit(t, &ma.program, "vm all_types")
		saved_body, saved_init := ma.program.jit_body, ma.program.jit_init
		ma.program.jit_body, ma.program.jit_init = nil, nil
		run_f32(&ma.program, bytes, AW, AH, ai[:], &scratch)
		ma.program.jit_body, ma.program.jit_init = saved_body, saved_init
		for py in 0 ..< AH {
			for px in 0 ..< AW {
				i := py * AW + px
				testing.expect_value(t, transmute([4]u32)aj[i], transmute([4]u32)ai[i])
			}
		}
		// Spot-check band 0, idx 1: col0 of m3 + [0.7*0.25, 0, 0]
		col0 := [4]f32{0.12 + 0.7 * 0.25, 0.23, 0.34, 1.0}
		for c in 0 ..< 4 {
			testing.expect(t, abs(aj[1][c] - col0[c]) < 1e-6)
		}
	}

	// 3) Compute shader reading Odin struct bytes.
	CompPush :: struct {
		gain: f32,
		m3:   matrix[3, 3]f32,
		k:    u32,
	}
	comp_ok_src := `#version 310 es
layout(local_size_x = 4) in;
push CompPush { float gain; mat3 m3; uint k; } u;
shared float sh[4];
void main() {
	uint id = gl_LocalInvocationID.x;
	vec3 r = u.m3 * vec3(float(id + u.k), 1.0, 2.0);
	sh[id] = r.x * u.gain;
	barrier();
}`
	mc, errs_c, ok_c := compile(comp_ok_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok_c, "vm comp compile: %s", format_errors(errs_c, context.temp_allocator))
	defer destroy(mc)
	if ok_c {
		testing.expect_value(t, mc.push.size, size_of(CompPush))
		cp := CompPush{gain = 2.0, m3 = 1, k = 3}
		bytes := ([^]u8)(&cp)[:size_of(CompPush)]
		scratch: Scratch
		defer scratch_destroy(&scratch)
		run_compute(&mc.program, bytes, {1, 1, 1}, &scratch)
		expect_jit(t, &mc.program, "vm compute")
		saved_body, saved_init := mc.program.jit_body, mc.program.jit_init
		mc.program.jit_body, mc.program.jit_init = nil, nil
		run_compute(&mc.program, bytes, {1, 1, 1}, &scratch)
		mc.program.jit_body, mc.program.jit_init = saved_body, saved_init
	}
}

@(test)
test_oplat_discard_derivatives :: proc(t: ^testing.T) {
	// Pins oksl's own CPU VM behavior (JIT == interpreter bit-for-bit): CPU keeps helper lanes
	// across partial-quad discard, whereas on GPUs under .Oplat `discard` terminates (OpTerminateInvocation
	// / early-return MSL) and derivatives after a non-uniform discard are undefined per GLSL.
	vs_src := `#version 300 es
push CutPush { float threshold; float scale; } u;
out float vx;
out float kill_flag;
void main() {
	vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	vx = p.x;
	kill_flag = p.y;
	gl_Position = vec4(p, 0.0, 1.0);
}`
	fs_src := `#version 300 es
precision highp float;
push CutPush { float threshold; float scale; } u;
in float vx;
in float kill_flag;
out vec4 col;
void main() {
	if (kill_flag > u.threshold) discard;
	float dx = dFdx(vx);
	float dy = dFdy(vx);
	col = vec4(dx * u.scale, dy * u.scale, vx, 1.0);
}`
	p, errs, ok := compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	testing.expectf(t, ok, "discard deriv pipeline: %s", format_errors(errs, context.temp_allocator))
	defer destroy_pipeline(p)
	if !ok {
		return
	}
	fm := p.fragment
	vx_off, kill_off := -1, -1
	for fin in fm.stage_inputs {
		if fin.name == "vx" {vx_off = fin.offset}
		if fin.name == "kill_flag" {kill_off = fin.offset}
	}
	testing.expect(t, vx_off >= 0 && kill_off >= 0)

	CutPush :: struct {
		threshold: f32,
		scale:     f32,
	}
	cp := CutPush{threshold = 0.5, scale = 4.0}
	bytes := ([^]u8)(&cp)[:size_of(CutPush)]

	Q :: 2
	rec := fm.varying_floats
	origin := [Q][2]i32{{0, 0}, {2, 0}}
	facing := [Q]bool{true, true}
	helpers: [Q]Quad_Lanes
	varyings := make([]f32, rec * Q * 4, context.temp_allocator)
	// For each quad q, lanes (0,1,2,3) are at (x0,y0),(x0+1,y0),(x0,y0+1),(x0+1,y0+1).
	// Set vx = lane_x * 2 + lane_y * 3 -> dFdx = 2.0 everywhere, dFdy = 3.0 everywhere!
	// Discard lane 1 in quad 0 (top-right) and lane 2 in quad 1 (bottom-left).
	for q in 0 ..< Q {
		for l in 0 ..< 4 {
			j := q * 4 + l
			lx := f32(l & 1)
			ly := f32(l >> 1)
			varyings[vx_off * Q * 4 + j] = lx * 2.0 + ly * 3.0
			discard_this := (q == 0 && l == 1) || (q == 1 && l == 2)
			varyings[kill_off * Q * 4 + j] = 1.0 if discard_this else 0.0
		}
	}

	out_j, out_i: [Q * 4][4]f32
	shaded_j, shaded_i: [Q]Quad_Lanes
	tgts_j := [1][][4]f32{out_j[:]}
	tgts_i := [1][][4]f32{out_i[:]}
	scratch: Scratch
	defer scratch_destroy(&scratch)

	run_fragment(&fm.program, bytes, {count = Q, origin = origin[:], front_facing = facing[:], helpers = helpers[:], varyings = varyings}, tgts_j[:], shaded_j[:], &scratch)
	expect_jit(t, &fm.program, "discard derivatives frag")
	saved_body, saved_init := fm.program.jit_body, fm.program.jit_init
	fm.program.jit_body, fm.program.jit_init = nil, nil
	run_fragment(&fm.program, bytes, {count = Q, origin = origin[:], front_facing = facing[:], helpers = helpers[:], varyings = varyings}, tgts_i[:], shaded_i[:], &scratch)
	fm.program.jit_body, fm.program.jit_init = saved_body, saved_init

	testing.expect_value(t, shaded_j[0], Quad_Lanes{0, 2, 3})
	testing.expect_value(t, shaded_j[1], Quad_Lanes{0, 1, 3})
	testing.expect_value(t, shaded_j[0], shaded_i[0])
	testing.expect_value(t, shaded_j[1], shaded_i[1])

	for q in 0 ..< Q {
		for l in 0 ..< 4 {
			if l not_in shaded_j[q] {
				continue
			}
			j := q * 4 + l
			testing.expect_value(t, transmute([4]u32)out_j[j], transmute([4]u32)out_i[j])
			// dFdx = 2.0 * scale(4) = 8.0, dFdy = 3.0 * scale(4) = 12.0 even in lanes paired with discarded lane (CPU VM).
			testing.expect_value(t, out_j[j][0], f32(8.0))
			testing.expect_value(t, out_j[j][1], f32(12.0))
		}
	}

	// Terminating discard inside a helper called from a loop exits control flow in both CPU engines.
	loop_src := `#version 300 es
precision highp float;
push LoopCut { int iters; float cut; } u;
out vec4 col;
void maybe_kill(int i, float x) {
	if (i == 0 && x > u.cut) {
		discard;
	}
}
void main() {
	float acc = 1.0;
	for (int i = 0; i < u.iters; i++) {
		maybe_kill(i, gl_FragCoord.x);
		acc += 1.0;
	}
	col = vec4(acc, 0.0, 0.0, 1.0);
}`
	ml, lerrs, lok := compile(loop_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, lok, "loop discard compile: %s", format_errors(lerrs, context.temp_allocator))
	defer destroy(ml)
	if lok {
		LoopCut :: struct {
			iters: i32,
			cut:   f32,
		}
		lc := LoopCut{iters = 4, cut = 1.0}
		lbytes := ([^]u8)(&lc)[:size_of(LoopCut)]
		lq := [1][4]f32{}
		// Render a 2x2 quad: x < 1 survives (acc = 5.0), x > 1 discards (unshaded).
		lo_j, lo_i: [4][4]f32
		ls_j, ls_i: [1]Quad_Lanes
		for k in 0 ..< 4 {
			lo_j[k] = {9, 9, 9, 9}
			lo_i[k] = {9, 9, 9, 9}
		}
		_ = lq
		orig := [1][2]i32{{0, 0}}
		fac := [1]bool{true}
		hlp := [1]Quad_Lanes{}
		t_j := [1][][4]f32{lo_j[:]}
		t_i := [1][][4]f32{lo_i[:]}
		run_fragment(&ml.program, lbytes, {count = 1, origin = orig[:], front_facing = fac[:], helpers = hlp[:]}, t_j[:], ls_j[:], &scratch)
		expect_jit(t, &ml.program, "discard loop frag")
		saved_b, saved_in := ml.program.jit_body, ml.program.jit_init
		ml.program.jit_body, ml.program.jit_init = nil, nil
		run_fragment(&ml.program, lbytes, {count = 1, origin = orig[:], front_facing = fac[:], helpers = hlp[:]}, t_i[:], ls_i[:], &scratch)
		ml.program.jit_body, ml.program.jit_init = saved_b, saved_in
		testing.expect_value(t, ls_j[0], Quad_Lanes{0, 2})
		testing.expect_value(t, ls_j[0], ls_i[0])
		testing.expect_value(t, lo_j[0], [4]f32{5, 0, 0, 1})
		testing.expect_value(t, lo_j[1], [4]f32{9, 9, 9, 9})
		testing.expect_value(t, lo_j, lo_i)
	}
}

@(test)
test_oplat_rung2_layout_and_msl :: proc(t: ^testing.T) {
	// Pointer after float, after vec3, after mat4; block align 8 without mat4; tail padding.
	PtrAfterFloat :: struct {
		f: f32,
		p: u64,
	}
	PtrAfterVec3 :: struct {
		v: [3]f32,
		p: u64,
	}
	PtrAfterMat4 :: struct {
		m: matrix[4, 4]f32,
		p: u64,
	}
	PtrTailPad :: struct {
		p: u64,
		f: f32,
	}
	// Pointee structs: Vertex, nested struct, struct with fixed array.
	Vertex :: struct {
		pos: [3]f32,
		uv:  [2]f32,
	}
	Inner :: struct {
		a:   [3]f32,
		k:   i32,
		arr: [3]f32,
	}
	Outer :: struct {
		h:    f32,
		in_s: Inner,
		tail: [3]f32,
	}
	#assert(size_of(PtrAfterFloat) == 16 && align_of(PtrAfterFloat) == 8 && offset_of(PtrAfterFloat, p) == 8)
	#assert(size_of(PtrAfterVec3) == 24 && align_of(PtrAfterVec3) == 8 && offset_of(PtrAfterVec3, p) == 16)
	#assert(size_of(PtrAfterMat4) == 80 && align_of(PtrAfterMat4) == 16 && offset_of(PtrAfterMat4, p) == 64)
	#assert(size_of(PtrTailPad) == 16 && align_of(PtrTailPad) == 8 && offset_of(PtrTailPad, p) == 0 && offset_of(PtrTailPad, f) == 8)
	#assert(size_of(Vertex) == 20 && align_of(Vertex) == 4 && offset_of(Vertex, pos) == 0 && offset_of(Vertex, uv) == 12)
	#assert(size_of(Inner) == 28 && align_of(Inner) == 4 && offset_of(Inner, k) == 12 && offset_of(Inner, arr) == 16)
	#assert(size_of(Outer) == 44 && align_of(Outer) == 4 && offset_of(Outer, in_s) == 4 && offset_of(Outer, tail) == 32)

	Layout_Case :: struct {
		name:      string,
		src:       string,
		want_sz:   int,
		want_al:   int,
		want_off:  int,
		want_decl: string,
	}
	cases := [?]Layout_Case{
		{
			"after_float",
			`#version 300 es
precision highp float;
push PtrAfterFloat { float f; readonly float* p; } u;
out vec4 c; void main() { c = vec4(u.f + u.p[0]); }`,
			size_of(PtrAfterFloat), align_of(PtrAfterFloat), int(offset_of(PtrAfterFloat, p)),
			"const device float* ok_p;",
		},
		{
			"after_vec3",
			`#version 300 es
precision highp float;
push PtrAfterVec3 { vec3 v; readonly vec2* p; } u;
out vec4 c; void main() { c = vec4(u.v, u.p[0].x); }`,
			size_of(PtrAfterVec3), align_of(PtrAfterVec3), int(offset_of(PtrAfterVec3, p)),
			"const device packed_float2* ok_p;",
		},
		{
			"after_mat4",
			`#version 300 es
precision highp float;
push PtrAfterMat4 { mat4 m; readonly float* p; } u;
out vec4 c; void main() { c = u.m[0] * u.p[0]; }`,
			size_of(PtrAfterMat4), align_of(PtrAfterMat4), int(offset_of(PtrAfterMat4, p)),
			"const device float* ok_p;",
		},
		{
			"tail_pad",
			`#version 300 es
precision highp float;
push PtrTailPad { readonly float* p; float f; } u;
out vec4 c; void main() { c = vec4(u.p[0], u.f, 0.0, 1.0); }`,
			size_of(PtrTailPad), align_of(PtrTailPad), int(offset_of(PtrTailPad, p)),
			"const device float* ok_p;",
		},
	}
	for lc in cases {
		m, errs, ok := compile(lc.src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
		testing.expectf(t, ok, "%s: %s", lc.name, format_errors(errs, context.temp_allocator))
		if ok {
			testing.expect_value(t, m.push.size, lc.want_sz)
			testing.expect_value(t, m.push.align, lc.want_al)
			pf, found := find_push_field(m, "p")
			testing.expect(t, found, lc.name)
			testing.expect_value(t, pf.kind, Push_Field_Kind.Pointer)
			testing.expect_value(t, pf.offset, lc.want_off)
			testing.expect_value(t, pf.size, 8)
			testing.expect(t, strings.contains(m.msl, lc.want_decl), lc.name)
			testing.expect(t, !strings.contains(m.msl, "const device uint*"), lc.name)
		}
		destroy(m)
	}

	// Pointee structs + nested struct + fixed array reflection + MSL buffer helper + --odin-asserts.
	struct_src := `#version 300 es
precision highp float;
struct Vertex { vec3 pos; vec2 uv; };
struct Inner { vec3 a; int k; float arr[3]; };
struct Outer { float h; Inner in_s; vec3 tail; };
push P {
	mat4 mvp;
	readonly Vertex* verts;
	readonly Outer* outers;
} u;
out vec4 col;
void main() {
	Vertex v = u.verts[0];
	Outer o = u.outers[0];
	col = u.mvp * vec4(v.pos, v.uv.x + o.in_s.arr[2] + o.tail.z);
}`
	ms, serrs, sok := compile(struct_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, sok, "pointee structs compile: %s", format_errors(serrs, context.temp_allocator))
	defer destroy(ms)
	if sok {
		find_struct :: proc(m: ^Module, name: string) -> (Buffer_Struct_Info, bool) {
			for st in m.structs {
				if st.name == name {
					return st, true
				}
			}
			return {}, false
		}
		sv, ok_v := find_struct(ms, "Vertex")
		si, ok_i := find_struct(ms, "Inner")
		so, ok_o := find_struct(ms, "Outer")
		testing.expect(t, ok_v && ok_i && ok_o, "missing pointee structs in Module.structs")
		testing.expect_value(t, sv.size, size_of(Vertex))
		testing.expect_value(t, sv.align, align_of(Vertex))
		testing.expect_value(t, sv.fields[1].offset, int(offset_of(Vertex, uv)))
		testing.expect_value(t, si.size, size_of(Inner))
		testing.expect_value(t, si.align, align_of(Inner))
		testing.expect_value(t, si.fields[1].offset, int(offset_of(Inner, k)))
		testing.expect_value(t, si.fields[2].offset, int(offset_of(Inner, arr)))
		testing.expect_value(t, so.size, size_of(Outer))
		testing.expect_value(t, so.align, align_of(Outer))
		testing.expect_value(t, so.fields[1].offset, int(offset_of(Outer, in_s)))
		testing.expect_value(t, so.fields[2].offset, int(offset_of(Outer, tail)))

		asserts := format_odin_asserts(ms, context.temp_allocator)
		testing.expect(t, strings.contains(asserts, "#assert(size_of(Vertex) == 20)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(Vertex, uv) == 12)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(P, verts) == 64)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(size_of(Outer) == 44)"), asserts)

		// MSL must declare typed pointee structs with static_asserts and unpackers (no const device uint* or oksl_buffer_*).
		testing.expectf(t, strings.contains(ms.msl, "const device oksl_push_Vertex* ok_verts;"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "const device oksl_push_Outer* ok_outers;"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "static_assert(sizeof(oksl_push_Vertex) == 20, \"\");"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "static_assert(alignof(oksl_push_Vertex) == 4, \"\");"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "static_assert(__builtin_offsetof(oksl_push_Vertex, ok_uv) == 12, \"\");"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "inline ok_Vertex oksl_unpack_Vertex(const device oksl_push_Vertex& p)"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "__builtin_offsetof(ok_P, ok_verts) == 64"), "%s", ms.msl)
		testing.expectf(t, !strings.contains(ms.msl, "const device uint*"), "%s", ms.msl)
		testing.expectf(t, !strings.contains(ms.msl, "oksl_buffer_verts"), "%s", ms.msl)
	}
}

@(test)
test_oplat_rung2_diagnostics :: proc(t: ^testing.T) {
	Case :: struct {
		name:    string,
		src:     string,
		opts:    Options,
		want:    Error_Code,
	}
	cases := [?]Case{
		{
			"unqualified ptr",
			`#version 300 es
precision highp float;
push P { float* p; } u;
out vec4 c; void main() { c = vec4(u.p[0]); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Readonly,
		},
		{
			"writeonly ptr",
			`#version 300 es
precision highp float;
push P { writeonly float* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Readonly,
		},
		{
			"coherent ptr",
			`#version 300 es
precision highp float;
push P { coherent float* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Readonly,
		},
		{
			"readonly ptr to bool",
			`#version 300 es
precision highp float;
push P { readonly bool* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to non-square mat2x3",
			`#version 300 es
precision highp float;
push P { readonly mat2x3* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to struct with non-square matrix",
			`#version 300 es
precision highp float;
struct S { vec3 a; mat3x2 m; };
push P { readonly S* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to struct with bool",
			`#version 300 es
precision highp float;
struct S { vec3 a; bool b; };
push P { readonly S* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to array",
			`#version 300 es
precision highp float;
push P { readonly float* p[4]; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to ptr",
			`#version 300 es
precision highp float;
push P { readonly float** p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to handle",
			`#version 300 es
precision highp float;
push P { readonly texture2D* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"ptr arithmetic",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
out vec4 c; void main() { c = vec4(u.p + 1); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Buffer_Use,
		},
		{
			"ptr comparison",
			`#version 300 es
precision highp float;
push P { readonly float* p; readonly float* q; } u;
out vec4 c; void main() { c = vec4(u.p == u.q ? 1.0 : 0.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Buffer_Use,
		},
		{
			"ptr assign to local",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
out vec4 c; void main() { float x = u.p; c = vec4(x); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Buffer_Use,
		},
		{
			"ptr passed to func",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
float f(float x) { return x; }
out vec4 c; void main() { c = vec4(f(u.p)); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Buffer_Use,
		},
		{
			"ptr length()",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
out vec4 c; void main() { c = vec4(float(u.p.length())); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Buffer_Use,
		},
		{
			"ptr write through index",
			`#version 300 es
precision highp float;
push P { readonly vec4* p; } u;
out vec4 c; void main() { u.p[0].x = 1.0; c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Read_Only,
		},
		{
			"ptr float index",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
out vec4 c; void main() { c = vec4(u.p[1.5]); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Index_Type,
		},
		{
			"ptr negative const index",
			`#version 300 es
precision highp float;
push P { readonly float* p; } u;
out vec4 c; void main() { c = vec4(u.p[-1]); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Index_Range,
		},
		{
			"fixed rule non-square matrix uniform",
			`uniform float2x3 uXform;
half4 main(float2 p) { return half4(uXform * p, 1.0); }`,
			{profile = .Sksl, stage = .Fragment, layout = .Oplat},
			.Oplat_Record_Type,
		},
		{
			"num_work_groups_uniform under Oplat rejected",
			`#version 310 es
layout(local_size_x = 1) in;
void main() { uvec3 n = gl_NumWorkGroups; }`,
			{profile = .Glsl, stage = .Compute, layout = .Oplat, num_work_groups_uniform = true},
			.Oplat_Num_Work_Groups,
		},
	}

	for dc in cases {
		m, errs, ok := compile(dc.src, dc.opts)
		testing.expectf(t, !ok && has_error_code(errs, dc.want), "%s: want %v, got ok=%v errs=%s", dc.name, dc.want, ok, format_errors(errs, context.temp_allocator))
		destroy(m)
	}

	nonsq_src := `uniform float2x3 uXform;
half4 main(float2 p) { return half4(uXform * p, 1.0); }`
	ns_sdl, ns_serrs, ns_sok := compile(nonsq_src, {profile = .Sksl, stage = .Fragment, layout = .Sdl_Gpu})
	testing.expectf(t, ns_sok && len(ns_serrs) == 0, "non-square matrix must be valid SkSL under Sdl_Gpu: %s", format_errors(ns_serrs, context.temp_allocator))
	destroy(ns_sdl)
	ns_op, ns_oerrs, ns_ook := compile(nonsq_src, {profile = .Sksl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, !ns_ook && len(ns_oerrs) == 1 && ns_oerrs[0].code == .Oplat_Record_Type, "non-square matrix under Oplat must produce only Oplat_Record_Type, got %s", format_errors(ns_oerrs, context.temp_allocator))
	destroy(ns_op)

	// Pipeline stage mismatch on pointee type or ptr-vs-value.
	vs_v3 := `#version 300 es
push P { readonly vec3* ptr; } u;
void main() { gl_Position = vec4(u.ptr[gl_VertexID], 1.0); }`
	fs_v4 := `#version 300 es
precision highp float;
push P { readonly vec4* ptr; } u;
out vec4 c; void main() { c = u.ptr[0]; }`
	pm1, perrs1, pok1 := compile_pipeline({vertex = vs_v3, fragment = fs_v4}, {layout = .Oplat})
	testing.expectf(t, !pok1 && has_error_code(perrs1, .Push_Stage_Field_Type), "pipeline pointee mismatch: %s", format_errors(perrs1, context.temp_allocator))
	destroy_pipeline(pm1)

	fs_val := `#version 300 es
precision highp float;
push P { vec3 ptr; } u;
out vec4 c; void main() { c = vec4(u.ptr, 1.0); }`
	pm2, perrs2, pok2 := compile_pipeline({vertex = vs_v3, fragment = fs_val}, {layout = .Oplat})
	testing.expectf(t, !pok2 && has_error_code(perrs2, .Push_Stage_Field_Type), "pipeline ptr-vs-value mismatch: %s", format_errors(perrs2, context.temp_allocator))
	destroy_pipeline(pm2)

	// Compute gl_NumWorkGroups works natively under .Oplat without num_work_groups_uniform (no fixed-rule record).
	mnw, nerrs, nw_ok := compile(
		`#version 310 es
layout(local_size_x = 1) in;
void main() { uint g = gl_NumWorkGroups.x; }`,
		{profile = .Glsl, stage = .Compute, layout = .Oplat},
	)
	testing.expectf(t, nw_ok, "native gl_NumWorkGroups: %s", format_errors(nerrs, context.temp_allocator))
	if nw_ok {
		testing.expect_value(t, mnw.push.size, 0)
		testing.expect_value(t, mnw.block_size, 0)
		expect_spirv_v13(t, "native_num_work_groups", mnw.spirv)
	}
	destroy(mnw)
}

@(test)
test_oplat_rung2_fixed_rule :: proc(t: ^testing.T) {
	// Header profiles (Shadertoy, SkSL): Builtins (128 B) + user uniforms.
	// Plain GLSL loose uniforms: user uniforms only starting at offset 0.
	Oplat_Uniform_Rec :: struct {
		using builtins: Builtins,
		u_scale:        f32,
		u_tint:         [3]f32,
		u_count:        i32,
		u_arr:          [3][2]f32,
	}
	Glsl_Uniform_Rec :: struct {
		u_scale: f32,
		u_tint:  [3]f32,
		u_count: i32,
		u_arr:   [3][2]f32,
	}
	#assert(size_of(Builtins) == 128)
	#assert(offset_of(Oplat_Uniform_Rec, u_scale) == 128)
	#assert(offset_of(Oplat_Uniform_Rec, u_tint) == 132)
	#assert(offset_of(Oplat_Uniform_Rec, u_count) == 144)
	#assert(offset_of(Oplat_Uniform_Rec, u_arr) == 148)
	#assert(size_of(Oplat_Uniform_Rec) == 172)
	#assert(offset_of(Glsl_Uniform_Rec, u_scale) == 0)
	#assert(offset_of(Glsl_Uniform_Rec, u_tint) == 4)
	#assert(offset_of(Glsl_Uniform_Rec, u_count) == 16)
	#assert(offset_of(Glsl_Uniform_Rec, u_arr) == 20)
	#assert(size_of(Glsl_Uniform_Rec) == 44)

	st_src := `uniform float u_scale;
uniform vec3 u_tint;
uniform int u_count;
uniform vec2 u_arr[3];
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = p / iResolution.xy;
	float cr = iChannelResolution[2].z;
	float ct = iChannelTime[1];
	c = vec4(uv.x * u_scale + u_arr[u_count].x, u_tint.z + ct, cr * 0.1 + iTime, 1.0);
}`
	sk_src := `uniform float3 iResolution;
uniform float iTime;
uniform float3 iChannelResolution[4];
uniform float iChannelTime[4];
uniform float u_scale;
uniform float3 u_tint;
uniform int u_count;
uniform float2 u_arr[3];
half4 main(float2 p) {
	return half4(p.x / iResolution.x * u_scale + u_arr[u_count].x, u_tint.y + iChannelTime[1], iChannelResolution[2].x * 0.01 + iTime, 1.0);
}`
	gl_src := `#version 300 es
precision highp float;
uniform float u_scale;
uniform vec3 u_tint;
uniform int u_count;
uniform vec2 u_arr[3];
out vec4 c;
void main() {
	c = vec4(u_scale + u_arr[u_count].y, u_tint.x, u_tint.z, 1.0);
}`
	Spec :: struct {
		name:    string,
		src:     string,
		profile: Profile,
		header:  bool,
	}
	specs := [?]Spec{
		{"shadertoy", st_src, .Shadertoy, true},
		{"sksl", sk_src, .Sksl, true},
		{"glsl_loose", gl_src, .Glsl, false},
	}

	b_val := Builtins {
		resolution         = {8, 4, 1},
		time               = 1.25,
		time_delta         = 0.016,
		frame              = 7,
		frame_rate         = 60,
		sample_rate        = 48000,
		mouse              = {1, 2, 3, 4},
		date               = {2026, 11, 28, 500},
		channel_resolution = {0 = {10, 20, 1}, 2 = {12, 34, 5}},
		channel_time       = {1 = 0.75},
	}

	scratch: Scratch
	defer scratch_destroy(&scratch)

	for sp in specs {
		m_op, e_op, ok_op := compile(sp.src, {profile = sp.profile, stage = .Fragment, layout = .Oplat})
		testing.expectf(t, ok_op, "%s oplat: %s", sp.name, format_errors(e_op, context.temp_allocator))
		m_sd, e_sd, ok_sd := compile(sp.src, {profile = sp.profile, stage = .Fragment, layout = .Sdl_Gpu})
		testing.expectf(t, ok_sd, "%s sdl: %s", sp.name, format_errors(e_sd, context.temp_allocator))
		if ok_op && ok_sd {
			testing.expect_value(t, m_op.push.name, "Oksl_Push")
			testing.expect_value(t, m_op.push.align, 8)
			if sp.profile == .Shadertoy {
				testing.expect_value(t, m_op.push.size, 40)
				testing.expect_value(t, len(m_op.push.fields), 9)
			} else {
				testing.expect_value(t, m_op.push.size, 8)
				testing.expect_value(t, len(m_op.push.fields), 1)
			}
			testing.expect_value(t, m_op.push.fields[0].name, "u")
			testing.expect_value(t, m_op.push.fields[0].kind, Push_Field_Kind.Pointer)

			u_s, _ := find_uniform(m_op, "u_scale")
			u_t, _ := find_uniform(m_op, "u_tint")
			u_c, _ := find_uniform(m_op, "u_count")
			u_a, _ := find_uniform(m_op, "u_arr")
			testing.expect_value(t, u_a.stride, size_of([2]f32))
			asserts := format_odin_asserts(m_op, context.temp_allocator)
			if sp.header {
				testing.expect_value(t, m_op.block_size, size_of(Oplat_Uniform_Rec))
				testing.expect_value(t, u_s.offset, int(offset_of(Oplat_Uniform_Rec, u_scale)))
				testing.expect_value(t, u_t.offset, int(offset_of(Oplat_Uniform_Rec, u_tint)))
				testing.expect_value(t, u_c.offset, int(offset_of(Oplat_Uniform_Rec, u_count)))
				testing.expect_value(t, u_a.offset, int(offset_of(Oplat_Uniform_Rec, u_arr)))
				testing.expect(t, strings.contains(asserts, "#assert(size_of(Oksl_Uniforms) == 172)"), asserts)
				testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Uniforms, iResolution) == 0)"), asserts)
				testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Uniforms, u_arr) == 148)"), asserts)
			} else {
				testing.expect_value(t, m_op.block_size, size_of(Glsl_Uniform_Rec))
				testing.expect_value(t, u_s.offset, int(offset_of(Glsl_Uniform_Rec, u_scale)))
				testing.expect_value(t, u_t.offset, int(offset_of(Glsl_Uniform_Rec, u_tint)))
				testing.expect_value(t, u_c.offset, int(offset_of(Glsl_Uniform_Rec, u_count)))
				testing.expect_value(t, u_a.offset, int(offset_of(Glsl_Uniform_Rec, u_arr)))
				testing.expect(t, strings.contains(asserts, "#assert(size_of(Oksl_Uniforms) == 44)"), asserts)
				testing.expect(t, !strings.contains(asserts, "iResolution"), asserts)
				testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Uniforms, u_arr) == 20)"), asserts)
			}
			testing.expect(t, !strings.contains(m_op.msl, "oksl_ur_"), m_op.msl)
			testing.expect(t, strings.contains(m_op.msl, "const device oksl_push_Oksl_Uniforms* ok_u;"), m_op.msl)
			testing.expect(t, strings.contains(m_op.msl, "u.ok_u->ok_u_scale"), m_op.msl)
			testing.expect(t, !strings.contains(m_op.msl, "const device uint*"), m_op.msl)

			// Populate both blocks identically and verify bit-identical VM parity in both JIT and interpreter.
			rec_op := slice.to_bytes(make([]u32, (m_op.block_size + 3) / 4, context.temp_allocator))[:m_op.block_size]
			rec_sd := slice.to_bytes(make([]u32, (m_sd.block_size + 3) / 4, context.temp_allocator))[:m_sd.block_size]
			write_builtins(m_op, rec_op, b_val)
			write_builtins(m_sd, rec_sd, b_val)
			for mod in ([2]struct { m: ^Module, b: []u8 }{{m_op, rec_op}, {m_sd, rec_sd}}) {
				set_uniform(mod.m, mod.b, "u_scale", {2.5})
				set_uniform(mod.m, mod.b, "u_tint", {0.1, 0.2, 0.3})
				set_uniform(mod.m, mod.b, "u_count", {2})
				set_uniform(mod.m, mod.b, "u_arr", {0.4, 0.5}, 0)
				set_uniform(mod.m, mod.b, "u_arr", {0.6, 0.7}, 1)
				set_uniform(mod.m, mod.b, "u_arr", {0.8, 0.9}, 2)
			}

			base_addr := u64(0x2000_4000)
			push_arr := [5]u64{base_addr, 0, 0, 0, 0}
			push_bytes := slice.bytes_from_ptr(&push_arr[0], m_op.push.size)
			spans := []Gpu_Span{{base = base_addr, bytes = rec_op}}
			out_op_j, out_op_i, out_sd: [8 * 4][4]f32
			run_f32(&m_sd.program, rec_sd, 8, 4, out_sd[:], &scratch)
			run_f32(&m_op.program, push_bytes, 8, 4, out_op_j[:], &scratch, {spans = spans})
			expect_jit(t, &m_op.program, sp.name)
			sb, si := m_op.program.jit_body, m_op.program.jit_init
			m_op.program.jit_body, m_op.program.jit_init = nil, nil
			run_f32(&m_op.program, push_bytes, 8, 4, out_op_i[:], &scratch, {spans = spans})
			m_op.program.jit_body, m_op.program.jit_init = sb, si
			for px in 0 ..< len(out_sd) {
				testing.expect_value(t, transmute([4]u32)out_op_j[px], transmute([4]u32)out_sd[px])
				testing.expect_value(t, transmute([4]u32)out_op_i[px], transmute([4]u32)out_sd[px])
			}
			expect_spirv_v13(t, sp.name, m_op.spirv)
		}
		destroy(m_op)
		destroy(m_sd)
	}

	// Corpus audit: classify every shader in testdata/ under .Oplat.
	if matches, gerr := filepath.glob("testdata/*", context.temp_allocator); gerr == nil {
		slice.sort(matches)
		compiled := make([dynamic]string, context.temp_allocator)
		rejected := make([dynamic]string, context.temp_allocator)
		for path in matches {
			opts, opt_ok := options_of_path(path)
			if !opt_ok {
				continue
			}
			opts.layout = .Oplat
			data, rerr := os.read_entire_file(path, context.temp_allocator)
			if rerr != nil {
				continue
			}
			mc, errs, mok := compile(string(data), opts)
			if mok {
				append(&compiled, filepath.base(path))
			} else if len(errs) > 0 {
				append(&rejected, fmt.tprintf("%s:%v", filepath.base(path), errs[0].code))
			}
			destroy(mc)
		}
		fmt.printfln("corpus oplat: compiled=%d %v", len(compiled), compiled[:])
		fmt.printfln("corpus oplat: rejected=%d %v", len(rejected), rejected[:])
		testing.expect(t, len(compiled) > 0 && len(rejected) > 0, "corpus audit should exercise both paths")
	}
}

@(test)
test_oplat_rung2_cpu_vm :: proc(t: ^testing.T) {
	// Rung-2 Draw vertex shader: vertex pulling from a span at non-zero base + negative/OOB/null/unresolved indices.
	Vertex :: struct {
		pos: [3]f32,
		uv:  [2]f32,
	}
	DrawPush :: struct {
		view_proj: matrix[4, 4]f32,
		verts:     u64,
		extra:     u64,
		tint:      [4]f32,
	}
	vs_src := `#version 300 es
struct Vertex { vec3 pos; vec2 uv; };
push DrawPush {
	mat4 view_proj;
	readonly Vertex* verts;
	readonly vec2* extra;
	vec4 tint;
} draw;
layout(location = 0) out vec4 v_out;
void main() {
	int idx = gl_VertexID - 1; // VertexID 0 passes negative -1 -> reads 0!
	Vertex v = draw.verts[idx];
	vec2 e = draw.extra[gl_VertexID];
	gl_Position = draw.view_proj * vec4(v.pos, 1.0);
	v_out = vec4(v.uv.x + e.x, v.uv.y + e.y, draw.tint.z, draw.tint.w);
}`
	mv, verrs, vok := compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	testing.expectf(t, vok, "rung2 vert compile: %s", format_errors(verrs, context.temp_allocator))
	defer destroy(mv)
	if !vok {
		return
	}

	// Layout verts inside a larger slab so we also test middle-of-span offset!
	slab_a := [?]Vertex{
		{pos = {99, 99, 99}, uv = {9, 9}}, // padding prefix (2 * 20 = 40 B)
		{pos = {88, 88, 88}, uv = {8, 8}},
		{pos = {1.0, 2.0, 3.0}, uv = {0.25, 0.5}},  // idx 0 -> VertexID 1
		{pos = {4.0, 5.0, 6.0}, uv = {0.75, 1.25}}, // idx 1 -> VertexID 2
		// idx 2..4 -> VertexID 3..5: out of truncated subslice (size below ends at index 2)!
	}
	slab_b := [4][2]f32{{10, 20}, {30, 40}, {50, 60}, {70, 80}}
	base_a := u64(0x1_0000_2000)
	base_b := u64(0x2_0000_4000)
	bytes_a := slice.bytes_from_ptr(&slab_a[0], 4 * size_of(Vertex)) // 80 bytes = 4 verts; ptr starts at byte 40 -> 2 verts valid!
	bytes_b := slice.bytes_from_ptr(&slab_b[0], size_of(slab_b))
	spans := []Gpu_Span{{base = base_a, bytes = bytes_a}, {base = base_b, bytes = bytes_b}}

	draw := DrawPush{
		view_proj = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		verts = base_a + u64(2 * size_of(Vertex)), // Middle of span_a!
		extra = base_b + 8,                        // Middle of span_b (index 1)!
		tint  = {0, 0, 7.0, 8.0},
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(DrawPush))
	scratch: Scratch
	defer scratch_destroy(&scratch)

	// 4 vertices:
	// vtx 0: draw.verts[-1] -> OOB -> {0,0,0}, {0,0}; draw.extra[0] -> {30, 40}
	// vtx 1: draw.verts[0] -> {1,2,3}, {0.25,0.5}; draw.extra[1] -> {50, 60}
	// vtx 2: draw.verts[1] -> {4,5,6}, {0.75,1.25}; draw.extra[2] -> {70, 80}
	// vtx 3: draw.verts[2] (past end of 80B span!) -> {0,0,0}, {0,0}; draw.extra[3] (OOB!) -> {0, 0}
	N :: 4
	pos_j, pos_i: [N][4]f32
	var_j := make([]f32, N * mv.varying_floats, context.temp_allocator)
	var_i := make([]f32, N * mv.varying_floats, context.temp_allocator)
	run_vertex(&mv.program, push_bytes, nil, N, pos_j[:], var_j, &scratch, {spans = spans})
	expect_jit(t, &mv.program, "rung2 vert")
	sb, si := mv.program.jit_body, mv.program.jit_init
	mv.program.jit_body, mv.program.jit_init = nil, nil
	run_vertex(&mv.program, push_bytes, nil, N, pos_i[:], var_i, &scratch, {spans = spans})
	mv.program.jit_body, mv.program.jit_init = sb, si

	want_pos := [N][4]f32{
		{0, 0, 0, 1},
		{1, 2, 3, 1},
		{4, 5, 6, 1},
		{0, 0, 0, 1},
	}
	want_v := [N][4]f32{
		{30, 40, 7, 8},
		{50.25, 60.5, 7, 8},
		{70.75, 81.25, 7, 8},
		{0, 0, 7, 8},
	}
	for k in 0 ..< N {
		testing.expect_value(t, transmute([4]u32)pos_j[k], transmute([4]u32)pos_i[k])
		testing.expect_value(t, transmute([4]u32)pos_j[k], transmute([4]u32)want_pos[k])
		testing.expect_value(t, transmute([4]u32)[4]f32{var_j[k * 4], var_j[k * 4 + 1], var_j[k * 4 + 2], var_j[k * 4 + 3]}, transmute([4]u32)want_v[k])
		for c in 0 ..< 4 {
			testing.expect_value(t, transmute(u32)var_j[k * 4 + c], transmute(u32)var_i[k * 4 + c])
		}
	}

	// Null, unaligned (+2), and unresolved pointers must read 0 cleanly on both engines.
	for bad_ptr in ([3]u64{0, base_a + 2, 0xdead_beef_0000}) {
		bad_draw := draw
		bad_draw.verts = bad_ptr
		bad_draw.extra = bad_ptr
		bbytes := slice.bytes_from_ptr(&bad_draw, size_of(DrawPush))
		bp_j, bp_i: [2][4]f32
		bv_j := make([]f32, 2 * mv.varying_floats, context.temp_allocator)
		bv_i := make([]f32, 2 * mv.varying_floats, context.temp_allocator)
		run_vertex(&mv.program, bbytes, nil, 2, bp_j[:], bv_j, &scratch, {spans = spans})
		mv.program.jit_body, mv.program.jit_init = nil, nil
		run_vertex(&mv.program, bbytes, nil, 2, bp_i[:], bv_i, &scratch, {spans = spans})
		mv.program.jit_body, mv.program.jit_init = sb, si
		testing.expect_value(t, transmute([4]u32)bp_j[0], transmute([4]u32)[4]f32{0, 0, 0, 1})
		testing.expect_value(t, transmute([4]u32)bp_j[0], transmute([4]u32)bp_i[0])
		testing.expect_value(t, bv_j[0], f32(0))
		testing.expect_value(t, bv_j[0], bv_i[0])
	}

	// Adjacent spans boundary: pointer at exact end of span0 (`span0.base + len(span0.bytes)`) must resolve into span1.
	{
		adj0 := [2]Vertex{{pos = {1, 1, 1}, uv = {0.1, 0.2}}, {pos = {2, 2, 2}, uv = {0.3, 0.4}}}
		adj1 := [1]Vertex{{pos = {9, 8, 7}, uv = {0.5, 0.6}}}
		adj_base := u64(0x3_0000_0000)
		adj_b0 := slice.bytes_from_ptr(&adj0[0], size_of(adj0))
		adj_b1 := slice.bytes_from_ptr(&adj1[0], size_of(adj1))
		adj_spans := []Gpu_Span{{base = adj_base, bytes = adj_b0}, {base = adj_base + u64(len(adj_b0)), bytes = adj_b1}}
		adj_draw := draw
		adj_draw.verts = adj_base + u64(len(adj_b0)) // Exact end of adj_b0 == start of adj_b1!
		adj_draw.extra = adj_base
		adj_bytes := slice.bytes_from_ptr(&adj_draw, size_of(DrawPush))
		ap_j, ap_i: [2][4]f32
		av_j := make([]f32, 2 * mv.varying_floats, context.temp_allocator)
		av_i := make([]f32, 2 * mv.varying_floats, context.temp_allocator)
		run_vertex(&mv.program, adj_bytes, nil, 2, ap_j[:], av_j, &scratch, {spans = adj_spans})
		mv.program.jit_body, mv.program.jit_init = nil, nil
		run_vertex(&mv.program, adj_bytes, nil, 2, ap_i[:], av_i, &scratch, {spans = adj_spans})
		mv.program.jit_body, mv.program.jit_init = sb, si
		// Vertex 1 reads draw.verts[0] from adj1 ({9, 8, 7}).
		testing.expect_value(t, transmute([4]u32)ap_j[1], transmute([4]u32)[4]f32{9, 8, 7, 1})
		testing.expect_value(t, transmute([4]u32)ap_j[1], transmute([4]u32)ap_i[1])
		testing.expect_value(t, transmute(u32)av_j[4], transmute(u32)av_i[4])
	}

	// Fragment and compute reading through pointers (with nested struct + fixed array).
	FragArrPush :: struct {
		items: u64,
		idx:   u32,
	}
	Item :: struct {
		v: [3]f32,
		w: [3]f32,
	}
	frag_src := `#version 300 es
precision highp float;
struct Item { vec3 v; float w[3]; };
push FragArrPush { readonly Item* items; uint idx; } fp;
out vec4 col;
void main() {
	Item it = fp.items[fp.idx];
	col = vec4(it.v + it.w[0], it.w[2]);
}`
	mf, ferrs, fok := compile(frag_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "frag ptr compile: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(mf)
	if fok {
		items := [2]Item{
			{v = {1, 2, 3}, w = {0.5, 1.5, 2.5}},
			{v = {10, 20, 30}, w = {2.0, 4.0, 6.0}},
		}
		ibase := u64(0x5000_1000)
		ibytes := slice.bytes_from_ptr(&items[0], size_of(items))
		fp := FragArrPush{items = ibase, idx = 1}
		fbytes := slice.bytes_from_ptr(&fp, size_of(fp))
		fj, fi: [4][4]f32
		run_f32(&mf.program, fbytes, 2, 2, fj[:], &scratch, {spans = {{base = ibase, bytes = ibytes}}})
		expect_jit(t, &mf.program, "rung2 frag")
		fsb, fsi := mf.program.jit_body, mf.program.jit_init
		mf.program.jit_body, mf.program.jit_init = nil, nil
		run_f32(&mf.program, fbytes, 2, 2, fi[:], &scratch, {spans = {{base = ibase, bytes = ibytes}}})
		mf.program.jit_body, mf.program.jit_init = fsb, fsi
		want := [4]f32{12, 22, 32, 6}
		for px in 0 ..< 4 {
			testing.expect_value(t, transmute([4]u32)fj[px], transmute([4]u32)fi[px])
			testing.expect_value(t, transmute([4]u32)fj[px], transmute([4]u32)want)
		}
	}

	comp_src := `#version 310 es
layout(local_size_x = 4) in;
struct Item { vec3 v; float w[3]; };
push FragArrPush { readonly Item* items; uint idx; } cp;
shared vec4 accum;
void main() {
	Item it = cp.items[cp.idx];
	accum = vec4(it.v, it.w[1]);
	barrier();
}`
	mc, cerrs, cok := compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "comp ptr compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		items := [2]Item{{v = {1, 2, 3}, w = {4, 5, 6}}, {v = {7, 8, 9}, w = {10, 11, 12}}}
		cbase := u64(0x6000_0000)
		cbytes := slice.bytes_from_ptr(&items[0], size_of(items))
		cp := FragArrPush{items = cbase, idx = 1}
		cpush := slice.bytes_from_ptr(&cp, size_of(cp))
		run_compute(&mc.program, cpush, {1, 1, 1}, &scratch, {spans = {{base = cbase, bytes = cbytes}}})
		expect_jit(t, &mc.program, "rung2 compute")
		csb, csi := mc.program.jit_body, mc.program.jit_init
		mc.program.jit_body, mc.program.jit_init = nil, nil
		run_compute(&mc.program, cpush, {1, 1, 1}, &scratch, {spans = {{base = cbase, bytes = cbytes}}})
		mc.program.jit_body, mc.program.jit_init = csb, csi
	}
}

@(test)
test_oplat_rung3_layout_and_msl :: proc(t: ^testing.T) {
	Odin_Push_R3 :: struct {
		a:   f32,
		tex: u32,
		smp: u32,
		arr: u32,
		b:   [2]f32,
	}
	#assert(size_of(Odin_Push_R3) == 24)
	#assert(align_of(Odin_Push_R3) == 4)
	#assert(offset_of(Odin_Push_R3, a) == 0)
	#assert(offset_of(Odin_Push_R3, tex) == 4)
	#assert(offset_of(Odin_Push_R3, smp) == 8)
	#assert(offset_of(Odin_Push_R3, arr) == 12)
	#assert(offset_of(Odin_Push_R3, b) == 16)

	src := `#version 300 es
precision highp float;
push Draw {
	float a;
	texture2D tex;
	sampler smp;
	texture2DArray arr;
	vec2 b;
} d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec4 c = texture(d.tex, d.smp, uv);
	vec4 l = texture(d.arr, d.smp, vec3(uv, d.a));
	fragColor = vec4(c.rgb + l.rgb, 1.0) + vec4(d.b, 0.0, 0.0);
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "compile r3: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}

	testing.expect_value(t, m.push.size, int(size_of(Odin_Push_R3)))
	testing.expect_value(t, m.push.align, int(align_of(Odin_Push_R3)))
	Expect_Field :: struct {
		name:   string,
		kind:   Push_Field_Kind,
		type:   Type,
		offset: int,
		size:   int,
	}
	expected := [?]Expect_Field{
		{"a", .Value, T_FLOAT, int(offset_of(Odin_Push_R3, a)), 4},
		{"tex", .Texture, T_TEXTURE_2D, int(offset_of(Odin_Push_R3, tex)), 4},
		{"smp", .Sampler, T_SAMPLER_HANDLE, int(offset_of(Odin_Push_R3, smp)), 4},
		{"arr", .Texture, T_TEXTURE_2D_ARRAY, int(offset_of(Odin_Push_R3, arr)), 4},
		{"b", .Value, Type{base = .Float, rows = 2}, int(offset_of(Odin_Push_R3, b)), 8},
	}
	for ef in expected {
		pf, found := find_push_field(m, ef.name)
		testing.expectf(t, found, "missing field %s", ef.name)
		if found {
			testing.expect_value(t, pf.kind, ef.kind)
			testing.expect_value(t, pf.type, ef.type)
			testing.expect_value(t, pf.offset, ef.offset)
			testing.expect_value(t, pf.size, ef.size)
		}
	}
	testing.expect_value(t, len(m.program.oplat_channels), 2)

	asserts := format_odin_asserts(m, context.temp_allocator)
	testing.expect(t, strings.contains(asserts, "#assert(size_of(Draw) == 24)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(align_of(Draw) == 4)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Draw, tex) == 4)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Draw, smp) == 8)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Draw, arr) == 12)"), asserts)

	testing.expect(t, strings.contains(m.msl, "struct Tables"), m.msl)
	testing.expect(t, strings.contains(m.msl, "static_assert(sizeof(Tables) == 80"), m.msl)
	testing.expect(t, strings.contains(m.msl, "static_assert(__builtin_offsetof(Tables, tex2d) == 0"), m.msl)
	testing.expect(t, strings.contains(m.msl, "static_assert(__builtin_offsetof(Tables, tex2d_array) == 8"), m.msl)
	i_t2d := strings.index(m.msl, "*tex2d;")
	i_t2da := strings.index(m.msl, "*tex2d_array;")
	testing.expect(t, i_t2d >= 0 && i_t2da >= 0 && i_t2d < i_t2da, "Tables field order unexpected")
	testing.expect(t, strings.contains(m.msl, "constant Tables& tables [[buffer(1)]]"), m.msl)
	testing.expect(t, strings.contains(m.msl, "constant Smp* oksl_smp [[buffer(2)]]"), m.msl)
	testing.expect(t, strings.contains(m.msl, "& 0xFFFFu"), m.msl)
	testing.expect(t, strings.contains(m.msl, "uint ok_tex;"), m.msl)
	testing.expect(t, strings.contains(m.msl, "uint ok_smp;"), m.msl)
	expect_spirv_v13(t, "r3_layout_and_msl", m.spirv)

	// Unused handle push fields must still lay out cleanly and emit no descriptor sets / tables.
	unused_src := `#version 300 es
precision highp float;
push Draw { texture2D tex; sampler smp; float alpha; } d;
layout(location = 0) out vec4 fragColor;
void main() { fragColor = vec4(d.alpha); }`
	mu, uerrs, uok := compile(unused_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, uok, "unused handles: %s", format_errors(uerrs, context.temp_allocator))
	defer destroy(mu)
	if uok {
		testing.expect_value(t, mu.push.size, 12)
		testing.expect_value(t, len(mu.program.oplat_channels), 0)
		testing.expect(t, !spirv_has_decor(mu.spirv, 34), "unexpected DescriptorSet when handles unused")
		testing.expect(t, !strings.contains(mu.msl, "struct Tables"), mu.msl)
		expect_spirv_v13(t, "r3_unused_handles", mu.spirv)
	}

	// Fixed-rule Shadertoy ALWAYS has 40-byte push (u + 4 pairs), even when no channels are sampled.
	st_none_src := `void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	fragColor = vec4(fragCoord / iResolution.xy, 0.0, 1.0);
}`
	mst, sterrs, stok := compile(st_none_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, stok, "st none: %s", format_errors(sterrs, context.temp_allocator))
	defer destroy(mst)
	if stok {
		testing.expect_value(t, mst.push.size, 40)
		testing.expect_value(t, len(mst.push.fields), 9)
		testing.expect_value(t, len(mst.program.oplat_channels), 0)
		testing.expect(t, !spirv_has_decor(mst.spirv, 34), "unexpected DescriptorSet for unsampled Shadertoy")
		testing.expect(t, !strings.contains(mst.msl, "struct Tables"), mst.msl)
	}

	// SkSL fixed-rule gets one (tex, smp) pair per declared child shader after u.
	sk_src := `uniform shader a;
uniform shader b;
uniform float gain;
half4 main(float2 coord) {
	return (a.eval(coord) + b.eval(coord)) * gain;
}`
	msk, skerrs, skok := compile(sk_src, {profile = .Sksl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, skok, "sk two children: %s", format_errors(skerrs, context.temp_allocator))
	defer destroy(msk)
	if skok {
		testing.expect_value(t, msk.push.size, 24)
		testing.expect_value(t, len(msk.push.fields), 5)
		testing.expect_value(t, len(msk.program.oplat_channels), 2)
		pf_at, fok1 := find_push_field(msk, "a_tex")
		pf_as, fok2 := find_push_field(msk, "a_smp")
		pf_bt, fok3 := find_push_field(msk, "b_tex")
		pf_bs, fok4 := find_push_field(msk, "b_smp")
		testing.expect(t, fok1 && pf_at.offset == 8 && pf_at.kind == .Texture)
		testing.expect(t, fok2 && pf_as.offset == 12 && pf_as.kind == .Sampler)
		testing.expect(t, fok3 && pf_bt.offset == 16 && pf_bt.kind == .Texture)
		testing.expect(t, fok4 && pf_bs.offset == 20 && pf_bs.kind == .Sampler)
		expect_spirv_v13(t, "r3_sksl_children", msk.spirv)
	}
}

@(test)
test_oplat_rung3_diagnostics_and_pipeline :: proc(t: ^testing.T) {
	Bad_Case :: struct {
		name:    string,
		src:     string,
		profile: Profile,
		stage:   Stage,
		code:    Error_Code,
	}
	bad_cases := [?]Bad_Case{
		{
			"local_texture_handle",
			`#version 300 es
			precision highp float;
			layout(location = 0) out vec4 c;
			void main() { texture2D t; c = vec4(0.0); }`,
			.Glsl, .Fragment, .Handle_Not_Push,
		},
		{
			"struct_storage_image",
			`#version 310 es
			precision highp float;
			struct S { image2D im; };
			void main() {}`,
			.Glsl, .Compute, .Struct_Sampler,
		},
		{
			"handle_struct_in_push_value",
			`#version 300 es
			precision highp float;
			struct S { texture2D t; };
			push Draw { S s; } d;
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Push_Unsupported_Field,
		},
		{
			"handle_array_in_push",
			`#version 300 es
			precision highp float;
			push Draw { texture2D ts[2]; } d;
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Sampler_Array,
		},
		{
			"out_param_handle",
			`#version 300 es
			precision highp float;
			push Draw { texture2D t; } d;
			void helper(out texture2D x) {}
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Handle_Out_Param,
		},
		{
			"compare_handles",
			`#version 300 es
			precision highp float;
			push Draw { texture2D a; texture2D b; } d;
			layout(location = 0) out vec4 c;
			void main() { c = (d.a == d.b) ? vec4(1.0) : vec4(0.0); }`,
			.Glsl, .Fragment, .Compare_Unsupported,
		},
		{
			"ternary_handles",
			`#version 300 es
			precision highp float;
			push Draw { texture2D a; texture2D b; sampler s; uint f; } d;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.f != 0u ? d.a : d.b, d.s, vec2(0.5)); }`,
			.Glsl, .Fragment, .Opaque_Ternary,
		},
		{
			"itexture2d_rejected",
			`#version 300 es
			precision highp float;
			push Draw { itexture2D t; } d;
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Push_Unsupported_Field,
		},
		{
			"utexture2d_rejected",
			`#version 300 es
			precision highp float;
			push Draw { utexture2D t; } d;
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Push_Unsupported_Field,
		},
		{
			"image2d_in_push_rejected",
			`#version 300 es
			precision highp float;
			push Draw { image2D t; } d;
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Compute_Only,
		},
		{
			"texture_without_sampler",
			`#version 300 es
			precision highp float;
			push Draw { texture2D t; } d;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.t, vec2(0.5)); }`,
			.Glsl, .Fragment, .Arg_Count,
		},
		{
			"sampler_as_texture",
			`#version 300 es
			precision highp float;
			push Draw { sampler s; } d;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.s, d.s, vec2(0.5)); }`,
			.Glsl, .Fragment, .Texture_Handle,
		},
		{
			"texture_with_two_textures",
			`#version 300 es
			precision highp float;
			push Draw { texture2D a; texture2D b; } d;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.a, d.b, vec2(0.5)); }`,
			.Glsl, .Fragment, .Sampler_Handle,
		},
		{
			"texture_proj_unsupported",
			`#version 300 es
			precision highp float;
			push Draw { texture2D t; sampler s; } d;
			layout(location = 0) out vec4 c;
			void main() { c = textureProj(d.t, d.s, vec3(0.5, 0.5, 1.0)); }`,
			.Glsl, .Fragment, .Unsupported_Texture_Call,
		},
		{
			"texture_offset_unsupported",
			`#version 300 es
			precision highp float;
			push Draw { texture2D t; sampler s; } d;
			layout(location = 0) out vec4 c;
			void main() { c = textureOffset(d.t, d.s, vec2(0.5), ivec2(1, 0)); }`,
			.Glsl, .Fragment, .Unsupported_Texture_Call,
		},
	}

	for bc in bad_cases {
		m, errs, ok := compile(bc.src, {profile = bc.profile, stage = bc.stage, layout = .Oplat})
		testing.expectf(t, !ok, "%s: expected failure", bc.name)
		has_code := false
		for e in errs {
			if e.code == bc.code {
				has_code = true
			}
		}
		testing.expectf(t, has_code, "%s: expected %v, got %s", bc.name, bc.code, format_errors(errs, context.temp_allocator))
		destroy(m)
	}

	// Helper parameter forwarding & multiple (tex, smp) pairs.
	helper_src := `#version 300 es
precision highp float;
push Draw { texture2D t0; sampler s0; sampler s1; } d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
vec4 leaf(texture2D t, sampler s, vec2 p) {
	return textureLod(t, s, p, 0.5);
}
vec4 mid(texture2D t, sampler s, vec2 p) {
	return leaf(t, s, p);
}
void main() {
	fragColor = 0.5 * (mid(d.t0, d.s0, uv) + mid(d.t0, d.s1, uv));
}`
	mh, herrs, hok := compile(helper_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, hok, "helper handles: %s", format_errors(herrs, context.temp_allocator))
	defer destroy(mh)
	if hok {
		testing.expect_value(t, len(mh.program.oplat_channels), 2)
		expect_spirv_v13(t, "r3_helper_handles", mh.spirv)
	}

	// Shadertoy helper taking sampler2D with two channels.
	st_helper_src := `vec4 grab(sampler2D ch, vec2 p) { return texture(ch, p); }
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord / iResolution.xy;
	fragColor = 0.5 * (grab(iChannel0, uv) + grab(iChannel1, uv));
}`
	mst, sterrs, stok := compile(st_helper_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, stok, "st helper: %s", format_errors(sterrs, context.temp_allocator))
	defer destroy(mst)
	if stok {
		testing.expect_value(t, len(mst.program.oplat_channels), 2)
		expect_spirv_v13(t, "r3_st_helper", mst.spirv)
	}

	// Pipeline push validation with texture + sampler fields (both matching and mismatching).
	p_vs := `#version 300 es
push Draw { texture2D tex; sampler smp; } d;
void main() {
	vec4 c = texelFetch(d.tex, ivec2(gl_VertexID & 1, 0), 0);
	gl_Position = vec4(c.xy, 0.0, 1.0);
}`
	p_fs_ok := `#version 300 es
precision highp float;
push Draw { texture2D tex; sampler smp; } d;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(d.tex, d.smp, vec2(0.25, 0.75));
}`
	p_fs_bad := `#version 300 es
precision highp float;
push Draw { texture2DArray tex; sampler smp; } d;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(d.tex, d.smp, vec3(0.25, 0.75, 0.0));
}`
	pok_m, perrs, pok := compile_pipeline({vertex = p_vs, fragment = p_fs_ok}, {layout = .Oplat})
	testing.expectf(t, pok, "pipeline ok: %s", format_errors(perrs, context.temp_allocator))
	destroy_pipeline(pok_m)

	pbad_m, pberrs, pbok := compile_pipeline({vertex = p_vs, fragment = p_fs_bad}, {layout = .Oplat})
	testing.expect(t, !pbok, "expected pipeline push texture mismatch error")
	testing.expect(t, len(pberrs) > 0, "expected error diagnostics")
	destroy_pipeline(pbad_m)
}

@(test)
test_oplat_rung3_cpu_vm :: proc(t: ^testing.T) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	// 1. 2D mipmapped texture, texture / textureLod / textureGrad / texelFetch / textureSize,
	// helper function with two (tex, smp) pairs sharing tex, plus generation bits in upper 16 bits.
	src2d := `#version 300 es
precision highp float;
push Draw {
	texture2D tex;
	sampler smp_lin;
	sampler smp_near;
	float lod;
} d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;

vec4 read_tex(texture2D t, sampler s, vec2 p, float l) {
	return textureLod(t, s, p, l);
}

void main() {
	vec4 a = texture(d.tex, d.smp_lin, uv);
	vec4 b = read_tex(d.tex, d.smp_near, uv + vec2(0.15, 0.25), d.lod);
	vec4 g = textureGrad(d.tex, d.smp_lin, uv, vec2(0.05, 0.0), vec2(0.0, 0.05));
	ivec2 sz = textureSize(d.tex, 0);
	vec4 f = texelFetch(d.tex, ivec2(1, 0) % max(sz, ivec2(1)), 0);
	fragColor = 0.25 * (a + b + g + f);
}`
	m, errs, ok := compile(src2d, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "compile r3 cpu: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}

	W, H :: 4, 4
	base_px := make([]u8, W * H * 4, context.temp_allocator)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			base_px[i + 0] = u8(40 + x * 55)
			base_px[i + 1] = u8(30 + y * 60)
			base_px[i + 2] = u8(20 + (x + y) * 30)
			base_px[i + 3] = 255
		}
	}
	n_levels := channel_level_count(W, H)
	lvl_bytes := channel_levels_bytes(.Rgba8, 4, W, H, n_levels, 1)
	backing := make([]u8, lvl_bytes, context.temp_allocator)
	levels: [CHANNEL_MAX_LEVELS]Channel_Level
	channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, W, H, 1)

	// Put conflicting filter/wrap on Channel_Image to prove Run_Options.samplers wins under .Oplat.
	img := Channel_Image{
		format = .Rgba8,
		pixels = base_px,
		width  = W,
		height = H,
		stride = W * 4,
		levels = levels[:n_levels - 1],
		filter = .Nearest,
		wrap   = {.Repeat, .Repeat},
	}
	// 0. Verify exported OPLAT_SAMPLERS matches gpu/ encoding (filter | u << 1 | v << 2).
	for idx in 0 ..< len(OPLAT_SAMPLERS) {
		want_filter: Channel_Filter = .Nearest if (idx & 1) != 0 else .Linear
		want_u: Channel_Wrap = .Repeat if (idx & 2) != 0 else .Clamp
		want_v: Channel_Wrap = .Repeat if (idx & 4) != 0 else .Clamp
		testing.expect_value(t, OPLAT_SAMPLERS[idx].filter, want_filter)
		testing.expect_value(t, OPLAT_SAMPLERS[idx].wrap[0], want_u)
		testing.expect_value(t, OPLAT_SAMPLERS[idx].wrap[1], want_v)
	}

	channel_build_levels(img)
	Push_2D :: struct {
		tex:      u32,
		smp_lin:  u32,
		smp_near: u32,
		lod:      f32,
	}

	// Compare bare indices (0, 0, 7) vs upper-16-bit generation tags using OPLAT_SAMPLERS:
	// index 0 is Linear|Clamp, index 7 is Nearest|Repeat.
	p_bare := Push_2D{tex = 0, smp_lin = 0, smp_near = 7, lod = 0.75}
	p_gen := Push_2D{tex = 0x1234_0000, smp_lin = 0xBEEF_0000, smp_near = 0xCAFE_0007, lod = 0.75}
	out_j, out_i, out_gen: [8 * 6][4]f32
	run_f32(&m.program, slice.bytes_from_ptr(&p_bare, size_of(p_bare)), 8, 6, out_j[:], &scratch, {
		textures = {img},
		samplers = OPLAT_SAMPLERS[:],
	})
	expect_jit(t, &m.program, "r3 2d jit")
	run_f32(&m.program, slice.bytes_from_ptr(&p_gen, size_of(p_gen)), 8, 6, out_gen[:], &scratch, {
		textures = {img},
		samplers = OPLAT_SAMPLERS[:],
	})
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	run_f32(&m.program, slice.bytes_from_ptr(&p_bare, size_of(p_bare)), 8, 6, out_i[:], &scratch, {
		textures = {img},
		samplers = OPLAT_SAMPLERS[:],
	})
	m.program.jit_body, m.program.jit_init = sb, si

	non_zero := false
	for px in 0 ..< len(out_j) {
		testing.expect_value(t, transmute([4]u32)out_j[px], transmute([4]u32)out_i[px])
		testing.expect_value(t, transmute([4]u32)out_j[px], transmute([4]u32)out_gen[px])
		if out_j[px].r > 0 || out_j[px].g > 0 {
			non_zero = true
		}
	}
	testing.expect(t, non_zero, "expected non-zero textured output")

	// Prove Run_Options.samplers actually switches filtering (changing index 7 to Linear must change pixels).
	smps_alt := OPLAT_SAMPLERS
	smps_alt[7].filter = .Linear
	out_alt: [8 * 6][4]f32
	run_f32(&m.program, slice.bytes_from_ptr(&p_bare, size_of(p_bare)), 8, 6, out_alt[:], &scratch, {
		textures = {img},
		samplers = smps_alt[:],
	})
	differs := false
	for px in 0 ..< len(out_j) {
		if transmute([4]u32)out_alt[px] != transmute([4]u32)out_j[px] {
			differs = true
			break
		}
	}
	testing.expect(t, differs, "changing sampler filter had no effect")

	// Empty handles (out-of-range index OR empty Channel_Image{}) resolve to a 1x1 zero texture:
	// samples/texelFetch read (0, 0, 0, 0) and textureSize reads (1, 1) / (1, 1, 1).
	empty2_src := `#version 300 es
precision highp float;
push Empty { texture2D tex; sampler smp; } d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
void main() {
	ivec2 sz = textureSize(d.tex, 0);
	vec4 s = texture(d.tex, d.smp, uv);
	vec4 f = texelFetch(d.tex, ivec2(0), 0);
	fragColor = vec4(vec2(sz), s.r + f.g, s.b + f.a);
}`
	me2, _, ok_e2 := compile(empty2_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expect(t, ok_e2)
	defer destroy(me2)
	if ok_e2 {
		Empty_Push :: struct { tex, smp: u32 }
		cases := [?]struct { p: Empty_Push, tex: []Channel_Image, smp: []Gpu_Sampler }{
			{Empty_Push{tex = 99, smp = 0}, {img}, OPLAT_SAMPLERS[:]},
			{Empty_Push{tex = 0, smp = 0}, {{}}, OPLAT_SAMPLERS[:]},
			{Empty_Push{tex = 0, smp = 0}, nil, nil},
		}
		for c_case in cases {
			ep := c_case.p
			pbytes := slice.bytes_from_ptr(&ep, size_of(Empty_Push))
			oj, oi: [2 * 2][4]f32
			run_f32(&me2.program, pbytes, 2, 2, oj[:], &scratch, {textures = c_case.tex, samplers = c_case.smp})
			expect_jit(t, &me2.program, "r3 empty 2d jit")
			esb, esi := me2.program.jit_body, me2.program.jit_init
			me2.program.jit_body, me2.program.jit_init = nil, nil
			run_f32(&me2.program, pbytes, 2, 2, oi[:], &scratch, {textures = c_case.tex, samplers = c_case.smp})
			me2.program.jit_body, me2.program.jit_init = esb, esi
			for px in 0 ..< len(oj) {
				testing.expect_value(t, oj[px], [4]f32{1, 1, 0, 0})
				testing.expect_value(t, oi[px], [4]f32{1, 1, 0, 0})
			}
		}
		// Valid 4x4 tex with out-of-range sampler resolves texture() to 0 while texelFetch/textureSize still read tex.
		p_bad_smp := Empty_Push{tex = 0, smp = 99}
		oj_bs, oi_bs: [2 * 2][4]f32
		pb_bs := slice.bytes_from_ptr(&p_bad_smp, size_of(p_bad_smp))
		run_f32(&me2.program, pb_bs, 2, 2, oj_bs[:], &scratch, {textures = {img}, samplers = OPLAT_SAMPLERS[:]})
		esb_bs, esi_bs := me2.program.jit_body, me2.program.jit_init
		me2.program.jit_body, me2.program.jit_init = nil, nil
		run_f32(&me2.program, pb_bs, 2, 2, oi_bs[:], &scratch, {textures = {img}, samplers = OPLAT_SAMPLERS[:]})
		me2.program.jit_body, me2.program.jit_init = esb_bs, esi_bs
		want_bs := [4]f32{4, 4, f32(base_px[1]) / 255.0, 1}
		for px in 0 ..< len(oj_bs) {
			testing.expect_value(t, oj_bs[px], want_bs)
			testing.expect_value(t, oi_bs[px], want_bs)
		}
	}

	empty3_src := `#version 300 es
precision highp float;
push EmptyArr { texture2DArray arr; sampler smp; } d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
void main() {
	ivec3 sz = textureSize(d.arr, 0);
	vec4 s = texture(d.arr, d.smp, vec3(uv, 0.0));
	fragColor = vec4(vec3(sz), s.r);
}`
	me3, _, ok_e3 := compile(empty3_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expect(t, ok_e3)
	defer destroy(me3)
	if ok_e3 {
		Empty3_Push :: struct { arr, smp: u32 }
		p3 := Empty3_Push{arr = 42, smp = 0}
		pbytes := slice.bytes_from_ptr(&p3, size_of(p3))
		oj3, oi3: [2 * 2][4]f32
		run_f32(&me3.program, pbytes, 2, 2, oj3[:], &scratch, {samplers = OPLAT_SAMPLERS[:]})
		expect_jit(t, &me3.program, "r3 empty arr jit")
		esb3, esi3 := me3.program.jit_body, me3.program.jit_init
		me3.program.jit_body, me3.program.jit_init = nil, nil
		run_f32(&me3.program, pbytes, 2, 2, oi3[:], &scratch, {samplers = OPLAT_SAMPLERS[:]})
		me3.program.jit_body, me3.program.jit_init = esb3, esi3
		for px in 0 ..< len(oj3) {
			testing.expect_value(t, oj3[px], [4]f32{1, 1, 1, 0})
			testing.expect_value(t, oi3[px], [4]f32{1, 1, 1, 0})
		}
	}

	// 2. texture2DArray with 2 layers + texelFetch + textureSize + generation bits.
	src_arr := `#version 300 es
precision highp float;
push Draw {
	texture2DArray arr;
	sampler smp;
	float layer;
} d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
void main() {
	ivec3 sz = textureSize(d.arr, 0);
	vec4 s = texture(d.arr, d.smp, vec3(uv, d.layer));
	vec4 f = texelFetch(d.arr, ivec3(0, 0, int(d.layer)), 0);
	fragColor = vec4(s.rgb, float(sz.z) * 0.1 + f.a * 0.5);
}`
	ma, aerrs, aok := compile(src_arr, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, aok, "compile r3 array: %s", format_errors(aerrs, context.temp_allocator))
	defer destroy(ma)
	if aok {
		AW, AH, ALAYERS :: 4, 4, 2
		arr_src := make([]u8, AW * AH * ALAYERS * 4, context.temp_allocator)
		for layer in 0 ..< ALAYERS {
			for y in 0 ..< AH {
				for x in 0 ..< AW {
					i := ((layer * AH + y) * AW + x) * 4
					arr_src[i + 0] = u8(255 if layer == 0 else 20)
					arr_src[i + 1] = u8(20 if layer == 0 else 255)
					arr_src[i + 2] = u8(x * 50)
					arr_src[i + 3] = u8(128 if layer == 0 else 200)
				}
			}
		}
		an_levels := channel_level_count(AW, AH)
		alvl_bytes := channel_levels_bytes(.Rgba8, 4, AW, AH, an_levels, ALAYERS)
		abacking := make([]u8, alvl_bytes, context.temp_allocator)
		alevels: [CHANNEL_MAX_LEVELS]Channel_Level
		channel_levels_layout(alevels[:an_levels - 1], abacking, .Rgba8, 4, AW, AH, ALAYERS)
		aimg := Channel_Image{
			format = .Rgba8,
			pixels = arr_src,
			width  = AW,
			height = AH,
			layers = ALAYERS,
			stride = AW * 4,
			levels = alevels[:an_levels - 1],
		}
		channel_build_levels(aimg)
		Push_Arr :: struct { arr, smp: u32, layer: f32 }
		pa1 := Push_Arr{arr = 0x0042_0000, smp = 0x0007_0000, layer = 1.0}
		out_aj, out_ai: [4 * 4][4]f32
		run_f32(&ma.program, slice.bytes_from_ptr(&pa1, size_of(pa1)), 4, 4, out_aj[:], &scratch, {
			textures = {aimg},
			samplers = {{filter = .Linear, wrap = {.Clamp, .Clamp}}},
		})
		expect_jit(t, &ma.program, "r3 array jit")
		asb, asi := ma.program.jit_body, ma.program.jit_init
		ma.program.jit_body, ma.program.jit_init = nil, nil
		run_f32(&ma.program, slice.bytes_from_ptr(&pa1, size_of(pa1)), 4, 4, out_ai[:], &scratch, {
			textures = {aimg},
			samplers = {{filter = .Linear, wrap = {.Clamp, .Clamp}}},
		})
		ma.program.jit_body, ma.program.jit_init = asb, asi
		for px in 0 ..< len(out_aj) {
			testing.expect_value(t, transmute([4]u32)out_aj[px], transmute([4]u32)out_ai[px])
			// Layer 1 has dominant green channel over red, and sz.z == 2.
			testing.expect(t, out_aj[px].g > out_aj[px].r, "expected layer 1 green > red")
		}
	}

	// 3. Fixed-rule Shadertoy & SkSL with textures: bit-identical between SDL_GPU and Oplat (JIT + interp).
	st_src := `uniform float mix_val;
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord / iResolution.xy;
	vec4 c0 = texture(iChannel0, uv);
	vec4 c1 = texture(iChannel1, uv * 0.5);
	fragColor = mix(c0, c1, mix_val) + vec4(iChannelResolution[0].xy * 0.01, 0.0, 0.0);
}`
	mst_op, _, ok_stop := compile(st_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	mst_sd, _, ok_stsd := compile(st_src, {profile = .Shadertoy, stage = .Fragment})
	testing.expect(t, ok_stop && ok_stsd)
	defer destroy(mst_op)
	defer destroy(mst_sd)
	if ok_stop && ok_stsd {
		rec_op := slice.to_bytes(make([]u32, (mst_op.block_size + 3) / 4, context.temp_allocator))[:mst_op.block_size]
		rec_sd := slice.to_bytes(make([]u32, (mst_sd.block_size + 3) / 4, context.temp_allocator))[:mst_sd.block_size]
		b := Builtins{
			resolution = {6, 4, 1},
			channel_resolution = {{4, 4, 1}, {4, 4, 1}, {}, {}},
		}
		write_builtins(mst_op, rec_op, b)
		write_builtins(mst_sd, rec_sd, b)
		set_uniform(mst_op, rec_op, "mix_val", {0.35})
		set_uniform(mst_sd, rec_sd, "mix_val", {0.35})
		img0 := img
		img0.filter = .Linear
		img0.wrap = {.Clamp, .Clamp}
		img1 := img
		img1.filter = .Nearest
		img1.wrap = {.Repeat, .Repeat}
		St_Push :: struct {
			u: u64,
			t0, s0, t1, s1, t2, s2, t3, s3: u32,
		}
		stp := St_Push{u = 0x3000_0000, t0 = 0x10000, s0 = 0, t1 = 0x20000, s1 = 7}
		sd_out, op_j, op_i: [6 * 4][4]f32
		run_f32(&mst_sd.program, rec_sd, 6, 4, sd_out[:], &scratch, {channel_images = {0 = img0, 1 = img1}})
		st_opts := Run_Options{
			spans    = {{base = stp.u, bytes = rec_op}},
			textures = {img0},
			samplers = OPLAT_SAMPLERS[:],
		}
		run_f32(&mst_op.program, slice.bytes_from_ptr(&stp, size_of(stp)), 6, 4, op_j[:], &scratch, st_opts)
		expect_jit(t, &mst_op.program, "r3 st jit")
		ssb, ssi := mst_op.program.jit_body, mst_op.program.jit_init
		mst_op.program.jit_body, mst_op.program.jit_init = nil, nil
		run_f32(&mst_op.program, slice.bytes_from_ptr(&stp, size_of(stp)), 6, 4, op_i[:], &scratch, st_opts)
		mst_op.program.jit_body, mst_op.program.jit_init = ssb, ssi
		for px in 0 ..< len(sd_out) {
			testing.expect_value(t, transmute([4]u32)op_j[px], transmute([4]u32)sd_out[px])
			testing.expect_value(t, transmute([4]u32)op_i[px], transmute([4]u32)sd_out[px])
		}
	}

	// SkSL fixed-rule child shader parity.
	sk_src := `uniform shader child;
uniform float weight;
half4 main(float2 coord) {
	return child.eval(coord / 8.0) * weight;
}`
	msk_op, _, ok_skop := compile(sk_src, {profile = .Sksl, stage = .Fragment, layout = .Oplat})
	msk_sd, _, ok_sksd := compile(sk_src, {profile = .Sksl, stage = .Fragment})
	testing.expect(t, ok_skop && ok_sksd)
	defer destroy(msk_op)
	defer destroy(msk_sd)
	if ok_skop && ok_sksd {
		rec_op := slice.to_bytes(make([]u32, (msk_op.block_size + 3) / 4, context.temp_allocator))[:msk_op.block_size]
		rec_sd := slice.to_bytes(make([]u32, (msk_sd.block_size + 3) / 4, context.temp_allocator))[:msk_sd.block_size]
		write_builtins(msk_op, rec_op, {resolution = {4, 4, 1}})
		write_builtins(msk_sd, rec_sd, {resolution = {4, 4, 1}})
		set_uniform(msk_op, rec_op, "weight", {0.75})
		set_uniform(msk_sd, rec_sd, "weight", {0.75})
		cimg := img
		cimg.filter = .Linear
		cimg.wrap = {.Clamp, .Clamp}
		Sk_Push :: struct { u: u64, ct, cs: u32 }
		skp := Sk_Push{u = 0x4000_0000, ct = 0, cs = 0}
		sd_out, op_j, op_i: [4 * 4][4]f32
		run_f32(&msk_sd.program, rec_sd, 4, 4, sd_out[:], &scratch, {channel_images = {0 = cimg}})
		sk_opts := Run_Options{spans = {{base = skp.u, bytes = rec_op}}, textures = {cimg}, samplers = OPLAT_SAMPLERS[:]}
		run_f32(&msk_op.program, slice.bytes_from_ptr(&skp, size_of(skp)), 4, 4, op_j[:], &scratch, sk_opts)
		expect_jit(t, &msk_op.program, "r3 sk jit")
		ssb, ssi := msk_op.program.jit_body, msk_op.program.jit_init
		msk_op.program.jit_body, msk_op.program.jit_init = nil, nil
		run_f32(&msk_op.program, slice.bytes_from_ptr(&skp, size_of(skp)), 4, 4, op_i[:], &scratch, sk_opts)
		msk_op.program.jit_body, msk_op.program.jit_init = ssb, ssi
		for px in 0 ..< len(sd_out) {
			testing.expect_value(t, transmute([4]u32)op_j[px], transmute([4]u32)sd_out[px])
			testing.expect_value(t, transmute([4]u32)op_i[px], transmute([4]u32)sd_out[px])
		}
	}

	// 4. Compute shader under .Oplat sampling texture2D and writing results to a buffer.
	// Note: compute writes go through a read-write pointer? Wait - read-write pointers are not supported,
	// so compute sampling writes nothing to pointers unless shared; here test compilation + texelFetch dispatch.
	comp_src := `#version 310 es
layout(local_size_x = 2, local_size_y = 2) in;
push Comp { texture2D tex; sampler smp; } cp;
shared vec4 accum[4];
void main() {
	uint idx = gl_LocalInvocationIndex;
	accum[idx] = textureLod(cp.tex, cp.smp, vec2(gl_GlobalInvocationID.xy) * 0.25, 0.0)
	           + texelFetch(cp.tex, ivec2(gl_LocalInvocationID.xy), 0);
	barrier();
}`
	mc, cerrs, cok := compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "r3 compute: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		Comp_Push :: struct { tex, smp: u32 }
		cp := Comp_Push{tex = 0, smp = 0}
		c_opts := Run_Options{textures = {img}, samplers = OPLAT_SAMPLERS[:]}
		run_compute(&mc.program, slice.bytes_from_ptr(&cp, size_of(cp)), {1, 1, 1}, &scratch, c_opts)
		expect_jit(t, &mc.program, "r3 compute jit")
		csb, csi := mc.program.jit_body, mc.program.jit_init
		mc.program.jit_body, mc.program.jit_init = nil, nil
		run_compute(&mc.program, slice.bytes_from_ptr(&cp, size_of(cp)), {1, 1, 1}, &scratch, c_opts)
		mc.program.jit_body, mc.program.jit_init = csb, csi
	}
}

@(test)
test_oplat_rung3_plain_glsl_samplers :: proc(t: ^testing.T) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	// Exact shape of onimite/examples/shader_passes/shaders/show.frag:
	// push Oksl_Push { u @0; uTrail_tex @8; uTrail_smp @12 }, size 16; iTime @0 in Oksl_Uniforms.
	show_src := `#version 300 es
precision highp float;
uniform sampler2D uTrail;
uniform float iTime;
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec4 tr = texture(uTrail, vUv);
	fragColor = vec4(tr.rgb * (0.5 + 0.5 * sin(iTime)), 1.0);
}`
	m_op, errs_op, ok_op := compile(show_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	m_sd, errs_sd, ok_sd := compile(show_src, {profile = .Glsl, stage = .Fragment})
	testing.expectf(t, ok_op, "show.frag oplat: %s", format_errors(errs_op, context.temp_allocator))
	testing.expectf(t, ok_sd, "show.frag sdl: %s", format_errors(errs_sd, context.temp_allocator))
	defer destroy(m_op)
	defer destroy(m_sd)
	if !ok_op || !ok_sd {
		return
	}

	Show_Rec :: struct { iTime: f32 }
	Show_Push :: struct { u: u64, uTrail_tex, uTrail_smp: u32 }
	#assert(size_of(Show_Rec) == 4)
	#assert(size_of(Show_Push) == 16)

	testing.expect_value(t, m_op.push.name, "Oksl_Push")
	testing.expect_value(t, m_op.push.size, int(size_of(Show_Push)))
	testing.expect_value(t, m_op.push.align, int(align_of(Show_Push)))
	testing.expect_value(t, len(m_op.push.fields), 3)
	pu, uok := find_push_field(m_op, "u")
	pt, tok := find_push_field(m_op, "uTrail_tex")
	ps, sok := find_push_field(m_op, "uTrail_smp")
	testing.expect(t, uok && pu.offset == int(offset_of(Show_Push, u)) && pu.size == 8 && pu.kind == .Pointer)
	testing.expect(t, tok && pt.offset == int(offset_of(Show_Push, uTrail_tex)) && pt.size == 4 && pt.kind == .Texture && pt.type == T_TEXTURE_2D)
	testing.expect(t, sok && ps.offset == int(offset_of(Show_Push, uTrail_smp)) && ps.size == 4 && ps.kind == .Sampler)

	ui_time, it_ok := find_uniform(m_op, "iTime")
	testing.expect(t, it_ok && ui_time.offset == int(offset_of(Show_Rec, iTime)))

	asserts := format_odin_asserts(m_op, context.temp_allocator)
	testing.expect(t, strings.contains(asserts, "#assert(size_of(Oksl_Uniforms) == 4)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Uniforms, iTime) == 0)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(size_of(Oksl_Push) == 16)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Push, uTrail_tex) == 8)"), asserts)
	testing.expect(t, strings.contains(asserts, "#assert(offset_of(Oksl_Push, uTrail_smp) == 12)"), asserts)
	expect_spirv_v13(t, "r3_show_frag", m_op.spirv)

	W, H :: 4, 4
	px_data := make([]u8, W * H * 4, context.temp_allocator)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			px_data[i + 0] = u8(25 + x * 60)
			px_data[i + 1] = u8(40 + y * 55)
			px_data[i + 2] = u8(10 + (x + y) * 30)
			px_data[i + 3] = 255
		}
	}
	img := Channel_Image{
		format = .Rgba8,
		pixels = px_data,
		width  = W,
		height = H,
		filter = .Nearest,
		wrap   = {.Repeat, .Repeat},
	}

	rec_op := slice.to_bytes(make([]u32, (m_op.block_size + 3) / 4, context.temp_allocator))[:m_op.block_size]
	rec_sd := slice.to_bytes(make([]u32, (m_sd.block_size + 3) / 4, context.temp_allocator))[:m_sd.block_size]
	set_uniform(m_op, rec_op, "iTime", {1.25})
	set_uniform(m_sd, rec_sd, "iTime", {1.25})

	sp := Show_Push{u = 0x5000_0000, uTrail_tex = 0x0002_0000, uTrail_smp = 0x0005_0007}
	pbytes := slice.bytes_from_ptr(&sp, size_of(sp))
	sd_out, op_j, op_i: [6 * 4][4]f32
	run_f32(&m_sd.program, rec_sd, 6, 4, sd_out[:], &scratch, {channel_images = {0 = img}})
	op_opts := Run_Options{spans = {{base = sp.u, bytes = rec_op}}, textures = {img}, samplers = OPLAT_SAMPLERS[:]}
	run_f32(&m_op.program, pbytes, 6, 4, op_j[:], &scratch, op_opts)
	expect_jit(t, &m_op.program, "r3 plain glsl show.frag")
	sb, si := m_op.program.jit_body, m_op.program.jit_init
	m_op.program.jit_body, m_op.program.jit_init = nil, nil
	run_f32(&m_op.program, pbytes, 6, 4, op_i[:], &scratch, op_opts)
	m_op.program.jit_body, m_op.program.jit_init = sb, si
	for px in 0 ..< len(sd_out) {
		testing.expect_value(t, transmute([4]u32)op_j[px], transmute([4]u32)sd_out[px])
		testing.expect_value(t, transmute([4]u32)op_i[px], transmute([4]u32)sd_out[px])
	}

	// Plain GLSL with uniform sampler2DArray and no scalar/vector uniforms.
	arr_src := `#version 300 es
precision highp float;
uniform sampler2DArray uArr;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(uArr, vec3(uv, 1.0)) + vec4(float(textureSize(uArr, 0).z));
}`
	ma_op, aerrs, aok := compile(arr_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	ma_sd, aserrs, asok := compile(arr_src, {profile = .Glsl, stage = .Fragment})
	testing.expectf(t, aok, "plain glsl array: %s", format_errors(aerrs, context.temp_allocator))
	testing.expectf(t, asok, "plain glsl array sdl: %s", format_errors(aserrs, context.temp_allocator))
	defer destroy(ma_op)
	defer destroy(ma_sd)
	if aok && asok {
		testing.expect_value(t, ma_op.push.size, 16)
		pa_t, pat_ok := find_push_field(ma_op, "uArr_tex")
		testing.expect(t, pat_ok && pa_t.offset == 8 && pa_t.type == T_TEXTURE_2D_ARRAY)
		expect_spirv_v13(t, "r3_plain_glsl_array", ma_op.spirv)
		a_asserts := format_odin_asserts(ma_op, context.temp_allocator)
		testing.expect(t, !strings.contains(a_asserts, "Oksl_Uniforms"), a_asserts)
		testing.expect(t, strings.contains(a_asserts, "#assert(size_of(Oksl_Push) == 16)"), a_asserts)

		AW, AH, AL :: 2, 2, 2
		apx := [AW * AH * AL * 4]u8{
			255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
			20, 200, 100, 255, 40, 210, 120, 255, 60, 220, 140, 255, 80, 230, 160, 255,
		}
		aimg := Channel_Image{format = .Rgba8, pixels = apx[:], width = AW, height = AH, layers = AL, filter = .Linear, wrap = {.Clamp, .Clamp}}
		Arr_Push :: struct { u: u64, uArr_tex, uArr_smp: u32 }
		ap := Arr_Push{uArr_tex = 0, uArr_smp = 0}
		ab := slice.bytes_from_ptr(&ap, size_of(ap))
		asd, aoj, aoi: [4 * 4][4]f32
		run_f32(&ma_sd.program, nil, 4, 4, asd[:], &scratch, {channel_images = {0 = aimg}})
		a_opts := Run_Options{textures = {aimg}, samplers = OPLAT_SAMPLERS[:]}
		run_f32(&ma_op.program, ab, 4, 4, aoj[:], &scratch, a_opts)
		expect_jit(t, &ma_op.program, "r3 plain glsl array")
		asb, asi := ma_op.program.jit_body, ma_op.program.jit_init
		ma_op.program.jit_body, ma_op.program.jit_init = nil, nil
		run_f32(&ma_op.program, ab, 4, 4, aoi[:], &scratch, a_opts)
		ma_op.program.jit_body, ma_op.program.jit_init = asb, asi
		for px in 0 ..< len(asd) {
			testing.expect_value(t, transmute([4]u32)aoj[px], transmute([4]u32)asd[px])
			testing.expect_value(t, transmute([4]u32)aoi[px], transmute([4]u32)asd[px])
		}
	}
}

when !ODIN_DISABLE_ASSERT {
	@(test)
	test_oplat_rung3_reject_legacy_opts :: proc(t: ^testing.T) {
		p := Program{layout = .Oplat}
		scratch: Scratch
		px := [4]u8{255, 0, 0, 255}
		im := Channel_Image{format = .Rgba8, pixels = px[:], width = 1, height = 1}
		push := [2]u32{0, 0}
		out: [1][4]f32
		testing.expect_assert_message(t, "oksl: do not pass Run_Options.channel_images under Layout.Oplat; use Run_Options.textures and Run_Options.samplers")
		run_f32(&p, slice.bytes_from_ptr(&push[0], 8), 1, 1, out[:], &scratch, {
			channel_images = {0 = im},
		})
	}
}

@(private = "file")
run_compute_both_engines :: proc(
	t: ^testing.T,
	p: ^Program,
	push: []u8,
	groups: [3]int,
	opts: Run_Options,
	name: string,
	reset: proc(user: rawptr),
	verify: proc(t: ^testing.T, engine: string, user: rawptr),
	user: rawptr,
	loc := #caller_location,
) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	expect_match_jit := p.jit_body != nil
	if expect_match_jit {
		if reset != nil {
			reset(user)
		}
		run_compute(p, push, groups, &scratch, opts)
		verify(t, "jit", user)
	}

	sb, si := p.jit_body, p.jit_init
	p.jit_body, p.jit_init = nil, nil
	defer {
		p.jit_body, p.jit_init = sb, si
	}
	if reset != nil {
		reset(user)
	}
	run_compute(p, push, groups, &scratch, opts)
	verify(t, "interp", user)
}

@(test)
test_oplat_rung4_compute_tex_and_layout :: proc(t: ^testing.T) {
	// 1. Verify texelFetch / textureSize / textureLod in compute shaders under .Oplat first.
	ctex_src := `#version 310 es
layout(local_size_x = 2, local_size_y = 2) in;
push CompTex {
	texture2D tex;
	sampler smp;
	writeonly vec4* out_px;
} c;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = textureSize(c.tex, 0);
	vec2 uv = (vec2(p) + vec2(0.5)) / vec2(sz);
	vec4 a = texelFetch(c.tex, p, 0);
	vec4 b = textureLod(c.tex, c.smp, uv, 0.0);
	c.out_px[p.y * sz.x + p.x] = a + b + vec4(float(sz.x), float(sz.y), 0.0, 0.0);
}`
	mc, cerrs, cok := compile(ctex_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "compute tex compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		expect_spirv_v13(t, "r4_compute_tex", mc.spirv)
		Testing_Ctx :: struct {
			got: [4][4]u32,
		}
		ctx: Testing_Ctx
		pixels := [2 * 2 * 4]u8{
			255, 0, 0, 255,   0, 255, 0, 255,
			0, 0, 255, 255,   255, 255, 255, 255,
		}
		tex := Channel_Image{format = .Rgba8, pixels = pixels[:], width = 2, height = 2}
		Push_CT :: struct { tex, smp: u32, out_px: u64 }
		cp := Push_CT{tex = 0, smp = 1, out_px = 0x1000_0000}
		opts := Run_Options{
			textures = {tex},
			samplers = OPLAT_SAMPLERS[:],
			spans    = {{base = cp.out_px, bytes = slice.to_bytes(ctx.got[:])}},
		}
		run_compute_both_engines(
			t,
			&mc.program,
			slice.bytes_from_ptr(&cp, size_of(cp)),
			{1, 1, 1},
			opts,
			"r4 compute tex",
			proc(u: rawptr) { slice.zero((^Testing_Ctx)(u).got[:]) },
			proc(t: ^testing.T, eng: string, u: rawptr) {
				got := slice.reinterpret([][4]f32, (^Testing_Ctx)(u).got[:])
				want := [4][4]f32{
					{4, 2, 0, 2},
					{2, 4, 0, 2},
					{2, 2, 2, 2},
					{4, 4, 2, 2},
				}
				for i in 0 ..< 4 {
					testing.expectf(t, got[i] == want[i], "%s px[%d] = %v, want %v", eng, i, got[i], want[i])
				}
			},
			&ctx,
		)
	}

	// 2. Layout oracle & reflection for the brief's Pass push block.
	pass_src := `#version 310 es
layout(local_size_x = 64) in;
struct Particle {
	vec2 pos;
	vec2 vel;
};
push Pass {
	Particle* particles;
	layout(rgba8) writeonly image2D out_img;
	layout(rgba8) image2D accum;
	uint* histogram;
	uint count;
} p;
void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= p.count) return;
	p.particles[i].pos += p.particles[i].vel;
	ivec2 q = ivec2(int(i), 0);
	float prev = imageLoad(p.accum, q).r;
	imageStore(p.accum, q, vec4(prev + 1.0, 0.0, 0.0, 1.0));
	imageStore(p.out_img, q, vec4(1.0, 0.5, 0.25, 1.0));
	atomicAdd(p.histogram[i & 3u], 1u);
}`
	mp, perrs, pok := compile(pass_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, pok, "pass compile: %s", format_errors(perrs, context.temp_allocator))
	defer destroy(mp)
	if pok {
		Particle_Odin :: struct { pos: [2]f32, vel: [2]f32 }
		Pass_Odin :: struct {
			particles: u64,
			out_img:   u32,
			accum:     u32,
			histogram: u64,
			count:     u32,
		}
		testing.expect_value(t, mp.push.name, "Pass")
		testing.expect_value(t, mp.push.size, size_of(Pass_Odin))
		testing.expect_value(t, mp.push.align, align_of(Pass_Odin))
		testing.expect_value(t, len(mp.push.fields), 5)

		f0, ok0 := find_push_field(mp, "particles")
		f1, ok1 := find_push_field(mp, "out_img")
		f2, ok2 := find_push_field(mp, "accum")
		f3, ok3 := find_push_field(mp, "histogram")
		f4, ok4 := find_push_field(mp, "count")
		testing.expect(t, ok0 && f0.kind == .Pointer && f0.offset == int(offset_of(Pass_Odin, particles)) && f0.size == 8 && !f0.readonly && !f0.writeonly)
		testing.expect(t, ok1 && f1.kind == .Image && f1.offset == int(offset_of(Pass_Odin, out_img)) && f1.size == 4 && f1.format == .Rgba8 && !f1.readonly && f1.writeonly)
		testing.expect(t, ok2 && f2.kind == .Image && f2.offset == int(offset_of(Pass_Odin, accum)) && f2.size == 4 && f2.format == .Rgba8 && !f2.readonly && !f2.writeonly)
		testing.expect(t, ok3 && f3.kind == .Pointer && f3.offset == int(offset_of(Pass_Odin, histogram)) && f3.size == 8 && !f3.readonly && !f3.writeonly)
		testing.expect(t, ok4 && f4.kind == .Value && f4.offset == int(offset_of(Pass_Odin, count)) && f4.size == 4)

		asserts := format_odin_asserts(mp, context.temp_allocator)
		testing.expect(t, strings.contains(asserts, "#assert(size_of(Particle) == 16)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(size_of(Pass) == 32)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(Pass, out_img) == 8)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(Pass, accum) == 12)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(Pass, histogram) == 16)"), asserts)
		testing.expect(t, strings.contains(asserts, "#assert(offset_of(Pass, count) == 24)"), asserts)
		expect_spirv_v13(t, "r4_pass_block", mp.spirv)
	}
}

@(test)
test_oplat_rung4_diagnostics :: proc(t: ^testing.T) {
	Case :: struct {
		name:  string,
		src:   string,
		stage: Stage,
		code:  Error_Code,
	}
	cases := []Case{
		{
			"writeonly_ptr_read",
			`#version 310 es
layout(local_size_x = 1) in;
push P { writeonly uint* out_buf; uint* res; } p;
void main() { p.res[0] = p.out_buf[0]; }`,
			.Compute, .Write_Only,
		},
		{
			"writeonly_ptr_compound_assign",
			`#version 310 es
layout(local_size_x = 1) in;
push P { writeonly uint* out_buf; } p;
void main() { p.out_buf[0] += 1u; }`,
			.Compute, .Write_Only,
		},
		{
			"writeonly_ptr_increment",
			`#version 310 es
layout(local_size_x = 1) in;
push P { writeonly uint* out_buf; } p;
void main() { p.out_buf[0]++; }`,
			.Compute, .Write_Only,
		},
		{
			"readonly_push_image_with_fmt",
			`#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) readonly image2D im; uint* dst; } p;
void main() { p.dst[0] = uint(imageLoad(p.im, ivec2(0)).x); }`,
			.Compute, .Push_Image_Readonly,
		},
		{
			"readonly_push_image_no_fmt",
			`#version 310 es
layout(local_size_x = 1) in;
push P { readonly image2D im; } p;
void main() { ivec2 s = imageSize(p.im); }`,
			.Compute, .Push_Image_Readonly,
		},
		{
			"push_image_missing_format",
			`#version 310 es
layout(local_size_x = 1) in;
push P { writeonly image2D im; } p;
void main() { imageStore(p.im, ivec2(0), vec4(1.0)); }`,
			.Compute, .Image_Format_Required,
		},
		{
			"push_image_in_fragment",
			`#version 300 es
precision highp float;
push P { layout(rgba8) writeonly image2D im; } p;
out vec4 o;
void main() { o = vec4(1.0); }`,
			.Fragment, .Compute_Only,
		},
		{
			"rw_pointer_in_vertex",
			`#version 300 es
push P { uint* buf; } p;
void main() { gl_Position = vec4(float(p.buf[0])); }`,
			.Vertex, .Push_Pointer_Readonly,
		},
		{
			"wo_pointer_in_fragment",
			`#version 300 es
precision highp float;
push P { writeonly uint* buf; } p;
out vec4 o;
void main() { o = vec4(1.0); }`,
			.Fragment, .Push_Pointer_Readonly,
		},
		{
			"atomic_on_float_field",
			`#version 310 es
layout(local_size_x = 1) in;
struct S { float f; };
push P { S* s; } p;
void main() { atomicAdd(p.s[0].f, 1.0); }`,
			.Compute, .No_Overload,
		},
		{
			"atomic_through_readonly_ptr",
			`#version 310 es
layout(local_size_x = 1) in;
push P { readonly uint* buf; } p;
void main() { atomicAdd(p.buf[0], 1u); }`,
			.Compute, .Read_Only,
		},
		{
			"atomic_through_writeonly_ptr",
			`#version 310 es
layout(local_size_x = 1) in;
push P { writeonly uint* buf; } p;
void main() { atomicAdd(p.buf[0], 1u); }`,
			.Compute, .Write_Only,
		},
		{
			"image_atomic_rejected",
			`#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) image2D im; } p;
void main() { imageAtomicAdd(p.im, ivec2(0), 1.0); }`,
			.Compute, .Unsupported_Image_Atomic,
		},
		{
			"image2d_array_in_push",
			`#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) writeonly image2DArray im; } p;
void main() {}`,
			.Compute, .Push_Unsupported_Field,
		},
		{
			"layout_on_pointer_in_push",
			`#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) uint* p; } b;
void main() {}`,
			.Compute, .Push_Unsupported_Field,
		},
	}
	for tc in cases {
		m, errs, ok := compile(tc.src, {profile = .Glsl, stage = tc.stage, layout = .Oplat})
		testing.expectf(t, !ok && has_error_code(errs, tc.code), "%s: expected %v, got ok=%v errs=%s", tc.name, tc.code, ok, format_errors(errs, context.temp_allocator))
		destroy(m)
	}

	// Storage image formats other than rgba8 and rgba16f are rejected under Layout.Oplat, while remaining accepted under Layout.Sdl_Gpu.
	Fmt_Case :: struct {
		fmt_name:  string,
		qual:      string,
		img_type:  string,
		sdl_qual:  string,
	}
	bad_oplat_fmts := []Fmt_Case{
		{"rgba32f", "writeonly ", "image2D", "writeonly "},
		{"r32f", "writeonly ", "image2D", "writeonly "},
		{"r32f", "", "image2D", ""},
		{"r32ui", "writeonly ", "uimage2D", "writeonly "},
		{"r32ui", "", "uimage2D", ""},
		{"r32i", "writeonly ", "iimage2D", "writeonly "},
		{"r32i", "", "iimage2D", ""},
	}
	for fc in bad_oplat_fmts {
		op_src := fmt.tprintf("#version 310 es\nlayout(local_size_x = 1) in;\npush P {{ layout(%s) %s%s bad_im; }} p;\nvoid main() {{}}\n", fc.fmt_name, fc.qual, fc.img_type)
		mo, oerrs, ook := compile(op_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, !ook && len(oerrs) == 1 && oerrs[0].code == .Oplat_Image_Format && oerrs[0].name == "bad_im" && oerrs[0].a == fc.fmt_name,
			"%s (%s) under Oplat: got ok=%v errs=%s", fc.fmt_name, fc.qual, ook, format_errors(oerrs, context.temp_allocator))
		if len(oerrs) > 0 {
			msg := error_message(oerrs[0], context.temp_allocator)
			testing.expectf(t, strings.contains(msg, "oplat") && strings.contains(msg, "rgba8") && strings.contains(msg, "rgba16f"), "bad message: %q", msg)
		}
		destroy(mo)

		sd_src := fmt.tprintf("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(%s) %suniform %s ok_im;\nvoid main() {{}}\n", fc.fmt_name, fc.sdl_qual, fc.img_type)
		ms, serrs, sok := compile(sd_src, {profile = .Glsl, stage = .Compute, layout = .Sdl_Gpu})
		testing.expectf(t, sok, "%s (%s) under Sdl_Gpu: %s", fc.fmt_name, fc.sdl_qual, format_errors(serrs, context.temp_allocator))
		destroy(ms)
	}

	// imageAtomic* on an already-rejected format reports Oplat_Image_Format cleanly first.
	ia_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(r32ui) uimage2D im; } p;
void main() { imageAtomicAdd(p.im, ivec2(0), 1u); }`
	mia, ia_errs, ia_ok := compile(ia_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, !ia_ok && len(ia_errs) >= 1 && ia_errs[0].code == .Oplat_Image_Format,
		"imageAtomic on r32ui: got ok=%v errs=%s", ia_ok, format_errors(ia_errs, context.temp_allocator))
	destroy(mia)

	// imageAtomic* on rgba8 emits only Unsupported_Image_Atomic (no downstream error).
	ia8_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) image2D im; } p;
void main() { imageAtomicAdd(p.im, ivec2(0), 1.0); }`
	mia8, ia8_errs, ia8_ok := compile(ia8_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, !ia8_ok && len(ia8_errs) == 1 && ia8_errs[0].code == .Unsupported_Image_Atomic,
		"imageAtomic on rgba8: got ok=%v errs=%s", ia8_ok, format_errors(ia8_errs, context.temp_allocator))
	destroy(mia8)
}

@(test)
test_oplat_rung4_spirv_and_msl :: proc(t: ^testing.T) {
	// Combined compute shader exercising:
	// - texture2D + sampler (binding 0 & 2)
	// - rgba8 storage images (binding 1), both writeonly & RW, plus layout-less helper param
	// - RW, WO, RO push pointers + struct fields + all 8 atomics (int & uint) + barriers
	full_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;

struct Item {
	vec4 v;
	int si;
	uint ui;
};

push AllCompute {
	readonly uint* ro_src;
	writeonly uint* wo_dst;
	Item* rw_items;
	texture2D tex;
	sampler smp;
	layout(rgba8) writeonly image2D dst_rgba8;
	layout(rgba8) image2D rw_rgba8;
} c;

void helper_write8(writeonly highp image2D im, ivec2 q, vec4 val) {
	imageStore(im, q, val);
}

void main() {
	ivec2 q = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = imageSize(c.dst_rgba8);
	vec4 samp = textureLod(c.tex, c.smp, vec2(q) / max(vec2(sz), vec2(1.0)), 0.0);
	uint r0 = c.ro_src[uint(q.x)];
	c.wo_dst[uint(q.x)] = r0 + 1u;

	c.rw_items[0].v = samp;
	atomicAdd(c.rw_items[0].si, 1);
	atomicMin(c.rw_items[0].si, 2);
	atomicMax(c.rw_items[0].si, -2);
	atomicAnd(c.rw_items[0].si, 7);
	atomicOr(c.rw_items[0].si, 8);
	atomicXor(c.rw_items[0].si, 3);
	int os = atomicExchange(c.rw_items[0].si, 5);
	atomicCompSwap(c.rw_items[0].si, os, 6);

	atomicAdd(c.rw_items[0].ui, 1u);
	atomicMin(c.rw_items[0].ui, 2u);
	atomicMax(c.rw_items[0].ui, 3u);
	atomicAnd(c.rw_items[0].ui, 7u);
	atomicOr(c.rw_items[0].ui, 8u);
	atomicXor(c.rw_items[0].ui, 3u);
	uint ou = atomicExchange(c.rw_items[0].ui, 5u);
	atomicCompSwap(c.rw_items[0].ui, ou, 6u);

	memoryBarrierBuffer();
	memoryBarrierImage();
	memoryBarrier();
	groupMemoryBarrier();
	barrier();

	helper_write8(c.dst_rgba8, q, samp);
	vec4 p8 = imageLoad(c.rw_rgba8, q);
	imageStore(c.rw_rgba8, q, p8 + vec4(float(ou & 15u) / 255.0, float(os & 15) / 255.0, 0.0, 0.0));
}`
	m, errs, ok := compile(full_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok, "r4 full_src compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}

	expect_spirv_v13(t, "r4_full_compute", m.spirv)

	// Verify SPIR-V descriptor sets/bindings, PSB decorations, image formats, mask, and Aligned 4.
	seen_bindings: [3]bool
	seen_img_fmts: [Image_Format]bool
	bad_set_or_binding := false
	names := make(map[u32]string, 32, context.temp_allocator)
	const_u32_val := make(map[u32]u32, 32, context.temp_allocator)
	u32_ty_id := u32(0)
	var_types := make(map[u32]u32, 32, context.temp_allocator)
	ptr_pointees := make(map[u32]struct{ sc, pt: u32 }, 32, context.temp_allocator)
	psb_has_non_writable := make(map[u32]bool, 8, context.temp_allocator)
	psb_has_non_readable := make(map[u32]bool, 8, context.temp_allocator)
	has_mask_ffff := false
	has_psb_aligned_load := false
	has_psb_aligned_store := false
	psb_ptr_vals := make(map[u32]bool, 64, context.temp_allocator)

	for i := 5; i < len(m.spirv); {
		wc := int(m.spirv[i] >> 16)
		op := Op(m.spirv[i] & 0xffff)
		if wc <= 0 || i + wc > len(m.spirv) {
			break
		}
		#partial switch op {
		case .Name:
			if wc >= 3 {
				id := m.spirv[i + 1]
				raw_bytes := slice.reinterpret([]u8, m.spirv[i + 2 : i + wc])
				nul := slice.bytes_from_ptr(raw_data(raw_bytes), len(raw_bytes))
				z := strings.index_byte(string(nul), 0)
				names[id] = string(nul[:z]) if z >= 0 else string(nul)
			}
		case .Type_Int:
			if wc >= 4 && m.spirv[i + 2] == 32 && m.spirv[i + 3] == 0 {
				u32_ty_id = m.spirv[i + 1]
			}
		case .Constant:
			if wc >= 4 && m.spirv[i + 1] == u32_ty_id {
				const_u32_val[m.spirv[i + 2]] = m.spirv[i + 3]
			}
		case .Type_Pointer:
			if wc >= 4 {
				ptr_pointees[m.spirv[i + 1]] = {sc = m.spirv[i + 2], pt = m.spirv[i + 3]}
			}
		case .Variable:
			if wc >= 4 {
				var_types[m.spirv[i + 2]] = m.spirv[i + 1]
			}
		case .Type_Image:
			// OpTypeImage id sampled_type dim depth arrayed ms sampled format
			if wc >= 9 && m.spirv[i + 7] == 2 {
				fcode := m.spirv[i + 8]
				for v, k in SPV_IMAGE_FORMATS {
					if v == fcode && k != .None {
						seen_img_fmts[k] = true
					}
				}
			}
		case .Decorate:
			if wc >= 4 && m.spirv[i + 2] == DEC_DESCRIPTOR_SET && m.spirv[i + 3] != 0 {
				bad_set_or_binding = true
			}
			if wc >= 4 && m.spirv[i + 2] == DEC_BINDING {
				b := m.spirv[i + 3]
				if b >= 3 {
					bad_set_or_binding = true
				} else {
					seen_bindings[b] = true
				}
			}
		case .Member_Decorate:
			if wc >= 4 && m.spirv[i + 2] == 0 {
				st := m.spirv[i + 1]
				if m.spirv[i + 3] == DEC_NON_WRITABLE {
					psb_has_non_writable[st] = true
				}
				if m.spirv[i + 3] == DEC_NON_READABLE {
					psb_has_non_readable[st] = true
				}
			}
		case .Bitwise_And:
			if wc >= 5 {
				if val, has := const_u32_val[m.spirv[i + 4]]; has && val == 0xFFFF {
					has_mask_ffff = true
				}
			}
		case .Access_Chain:
			if wc >= 4 {
				if info, is_p := ptr_pointees[m.spirv[i + 1]]; is_p && info.sc == SC_PHYSICAL_STORAGE_BUFFER {
					psb_ptr_vals[m.spirv[i + 2]] = true
				}
			}
		case .Load:
			if wc >= 6 && psb_ptr_vals[m.spirv[i + 3]] && m.spirv[i + 4] == MEM_ALIGNED && m.spirv[i + 5] == 4 {
				has_psb_aligned_load = true
			}
		case .Store:
			if wc >= 5 && psb_ptr_vals[m.spirv[i + 1]] && m.spirv[i + 3] == MEM_ALIGNED && m.spirv[i + 4] == 4 {
				has_psb_aligned_store = true
			}
		}
		i += wc
	}
	testing.expect(t, !bad_set_or_binding, "unexpected descriptor set or binding")
	testing.expect(t, seen_bindings[0] && seen_bindings[1] && seen_bindings[2], "expected bindings 0, 1, and 2")
	testing.expect(t, seen_img_fmts[.Rgba8], "missing SPIR-V OpTypeImage format Rgba8")
	for f in ([?]Image_Format{.Rgba16f, .Rgba32f, .R32f, .R32ui, .R32i}) {
		testing.expectf(t, !seen_img_fmts[f], "unexpected SPIR-V OpTypeImage format %v", f)
	}
	seen_ro, seen_rw, seen_wo := false, false, false
	for id, nm in names {
		if strings.has_prefix(nm, "Oksl_Psb_RO_") {
			seen_ro = true
			testing.expect(t, psb_has_non_writable[id], "readonly PSB missing NonWritable")
		} else if strings.has_prefix(nm, "Oksl_Psb_RW_") {
			seen_rw = true
			testing.expect(t, !psb_has_non_writable[id] && !psb_has_non_readable[id], "read-write PSB has unexpected access decoration")
		} else if strings.has_prefix(nm, "Oksl_Psb_WO_") {
			seen_wo = true
			testing.expect(t, psb_has_non_readable[id], "writeonly PSB missing NonReadable")
		}
	}
	testing.expect(t, seen_ro && seen_rw && seen_wo, "missing Oksl_Psb RO/RW/WO block type names")
	testing.expect(t, has_mask_ffff, "missing 0xFFFF image handle mask in SPIR-V")
	testing.expect(t, has_psb_aligned_load && has_psb_aligned_store, "missing Aligned 4 on PhysicalStorageBuffer load/store")

	// Check MSL declarations & table views.
	for sub in ([?]string{
		"const device uint* ok_ro_src;",
		"device uint* ok_wo_dst;",
		"device oksl_push_Item* ok_rw_items;",
		"static_assert(sizeof(oksl_push_Item) == 24, \"\");",
		"(device atomic_int*)&(u.ok_rw_items[0u].ok_si)",
		"(device atomic_uint*)&(u.ok_rw_items[0u].ok_ui)",
		"uint ok_dst_rgba8;",
		"constant ok_AllCompute& u [[buffer(0)]]",
		"constant Tables& tables [[buffer(1)]]",
		"constant Smp* oksl_smp [[buffer(2)]]",
		"oksl_fence(",
		"tables.img2d_w[(u.ok_dst_rgba8) & 0xFFFFu].t",
		"tables.img2d_rw[(u.ok_rw_rgba8) & 0xFFFFu].t",
	}) {
		testing.expectf(t, strings.contains(m.msl, sub), "MSL missing %q", sub)
	}
}

@(test)
test_oplat_rung4_corpus_ports :: proc(t: ^testing.T) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	compile_both :: proc(t: ^testing.T, name, sdl_src, oplat_src: string) -> (ms, mo: ^Module, ok: bool) {
		errs_s, errs_o: []Error
		ok_s, ok_o: bool
		ms, errs_s, ok_s = compile(sdl_src, {profile = .Glsl, stage = .Compute})
		mo, errs_o, ok_o = compile(oplat_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok_s, "%s sdl: %s", name, format_errors(errs_s, context.temp_allocator))
		testing.expectf(t, ok_o, "%s oplat: %s", name, format_errors(errs_o, context.temp_allocator))
		if ok_o {
			expect_spirv_v13(t, name, mo.spirv)
			testing.expect_value(t, mo.program.jit_body != nil, ms.program.jit_body != nil)
			if name == "particles" || name == "downsample" || name == "resample" || name == "nv12" || name == "image_war" {
				expect_jit(t, &mo.program, name)
			}
		}
		return ms, mo, ok_s && ok_o
	}

	// 1. particles.comp
	{
		sdl_src := #load("testdata/particles.comp", string)
		oplat_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 2) in;
struct Particle {
	vec3 pos;
	float mass;
	vec3 vel;
	uint steps;
};
push ParticlesPush {
	Particle* items;
	readonly vec4* impulses;
	float uDt;
	uint uCount;
} p;
const uint GROUP_THREADS = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
void advance(inout vec3 pos, vec3 vel, float dt) { pos += vel * dt; }
void main() {
	uvec3 grid = gl_NumWorkGroups * gl_WorkGroupSize;
	uvec3 gid = gl_GlobalInvocationID;
	uint linear = (gid.z * grid.y + gid.y) * grid.x + gid.x;
	uint group_linear = ((gl_WorkGroupID.z * gl_NumWorkGroups.y + gl_WorkGroupID.y) * gl_NumWorkGroups.x + gl_WorkGroupID.x) * GROUP_THREADS + gl_LocalInvocationIndex;
	if (linear >= p.uCount || gl_LocalInvocationID.z >= gl_WorkGroupSize.z) {
		return;
	}
	vec4 imp = p.impulses[group_linear & 15u];
	float inv_m = 1.0 / max(p.items[linear].mass, 0.25);
	p.items[linear].vel += imp.xyz * (p.uDt * inv_m);
	advance(p.items[linear].pos, p.items[linear].vel, p.uDt);
	p.items[linear].pos.xy += vec2(imp.w * 0.125, -imp.w * 0.125);
	p.items[linear].steps++;
}`
		ms, mo, ok := compile_both(t, "particles", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			N :: 96
			forces := make([]u32, 16 * 4, context.temp_allocator)
			for &f, i in forces { f = transmute(u32)(f32((i % 9) - 4) * 0.25) }
			state_sd := make([]u32, N * 8, context.temp_allocator)
			state_op := make([]u32, N * 8, context.temp_allocator)
			for i in 0 ..< N {
				b := i * 8
				state_sd[b + 0] = transmute(u32)(f32(i) * 0.5)
				state_sd[b + 1] = transmute(u32)(f32(i % 7) * -0.25)
				state_sd[b + 2] = transmute(u32)(f32(i % 5) * 0.75)
				state_sd[b + 3] = transmute(u32)(f32(0.5 + f32(i % 4) * 0.5))
				state_sd[b + 4] = transmute(u32)(f32(i % 3) * 0.125)
				state_sd[b + 5] = transmute(u32)(f32(i % 4) * -0.125)
				state_sd[b + 6] = transmute(u32)(f32(0.25))
				state_sd[b + 7] = u32(i)
			}
			ub := make([]u8, ms.block_size, context.temp_allocator)
			set_uniform(ms, ub, "uDt", {0.0625})
			set_uniform(ms, ub, "uCount", {f32(N)})
			run_compute(&ms.program, ub, {3, 1, 1}, &scratch, {buffers = {forces, state_sd}})

			P_Push :: struct { items, impulses: u64, dt: f32, count: u32 }
			pp := P_Push{items = 0x1000_0000, impulses = 0x2000_0000, dt = 0.0625, count = N}
			pb := slice.bytes_from_ptr(&pp, size_of(pp))
			Ctx :: struct { orig, buf, forces: []u32 }
			ctx := Ctx{orig = state_sd, buf = state_op, forces = forces}
			opts := Run_Options{spans = {{pp.items, slice.to_bytes(state_op)}, {pp.impulses, slice.to_bytes(forces)}}}
			run_compute_both_engines(t, &mo.program, pb, {3, 1, 1}, opts, "particles",
				proc(u: rawptr) {
					c := (^Ctx)(u)
					for i in 0 ..< N {
						b := i * 8
						c.buf[b + 0] = transmute(u32)(f32(i) * 0.5)
						c.buf[b + 1] = transmute(u32)(f32(i % 7) * -0.25)
						c.buf[b + 2] = transmute(u32)(f32(i % 5) * 0.75)
						c.buf[b + 3] = transmute(u32)(f32(0.5 + f32(i % 4) * 0.5))
						c.buf[b + 4] = transmute(u32)(f32(i % 3) * 0.125)
						c.buf[b + 5] = transmute(u32)(f32(i % 4) * -0.125)
						c.buf[b + 6] = transmute(u32)(f32(0.25))
						c.buf[b + 7] = u32(i)
					}
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.buf, c.orig), "particles %s mismatch", eng)
				}, &ctx)
		}
	}

	// 2. grid_bin.comp
	{
		sdl_src := #load("testdata/grid_bin.comp", string)
		oplat_src := `#version 310 es
layout(local_size_x = 32, local_size_y = 4) in;
push GridPush {
	readonly uvec2* items;
	writeonly uint* words;
} g;
shared uint sh_counts[16];
shared uint sh_offsets[16];
shared uint sh_scan_tmp[16];
shared uint sh_cell[128];
void main() {
	uint tid = gl_LocalInvocationIndex;
	uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
	if (tid < 16u) { sh_counts[tid] = 0u; }
	barrier();
	uvec2 item = g.items[(wg * 128u + tid) & 2047u];
	uint cell = (item.x ^ (item.y >> 4u) ^ tid) & 15u;
	sh_cell[tid] = cell;
	atomicAdd(sh_counts[cell], 1u);
	barrier();
	if (tid < 16u) { sh_offsets[tid] = tid > 0u ? sh_counts[tid - 1u] : 0u; }
	barrier();
	for (uint stride = 1u; stride < 16u; stride <<= 1u) {
		if (tid < 16u) {
			uint v = sh_offsets[tid];
			if (tid >= stride) { v += sh_offsets[tid - stride]; }
			sh_scan_tmp[tid] = v;
		}
		barrier();
		if (tid < 16u) { sh_offsets[tid] = sh_scan_tmp[tid]; }
		barrier();
	}
	uint rank = 0u;
	for (uint j = 0u; j < tid; ++j) {
		if (sh_cell[j] == cell) { rank += 1u; }
	}
	uint base = (wg & 23u) * 160u;
	if (tid < 16u) {
		g.words[base + tid] = sh_offsets[tid];
		g.words[base + 16u + tid] = sh_counts[tid];
	}
	uint dst = sh_offsets[cell] + rank;
	g.words[base + 32u + dst] = (tid << 8u) | cell;
}`
		ms, mo, ok := compile_both(t, "grid_bin", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			pieces := make([]u32, 2048 * 2, context.temp_allocator)
			for &w, i in pieces { w = u32(i * 2654435761) }
			grid_sd := make([]u32, 4 * 160, context.temp_allocator)
			grid_op := make([]u32, 4 * 160, context.temp_allocator)
			run_compute(&ms.program, nil, {2, 2, 1}, &scratch, {buffers = {pieces, grid_sd}})
			P :: struct { items, words: u64 }
			pp := P{0x1000_0000, 0x2000_0000}
			Ctx :: struct { orig, buf: []u32 }
			ctx := Ctx{grid_sd, grid_op}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&pp, size_of(pp)), {2, 2, 1},
				{spans = {{pp.items, slice.to_bytes(pieces)}, {pp.words, slice.to_bytes(grid_op)}}},
				"grid_bin",
				proc(u: rawptr) { slice.zero((^Ctx)(u).buf) },
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.buf, c.orig), "grid_bin %s mismatch", eng)
				}, &ctx)
		}
	}

	// 3. histogram.comp
	{
		sdl_src := #load("testdata/histogram.comp", string)
		oplat_src := `#version 310 es
layout(local_size_x = 16, local_size_y = 8) in;
push HistPush {
	readonly uint* words;
	uint* bins;
} h;
shared uint sh_bins[256];
shared uint sh_pair_sum;
void main() {
	uint tid = gl_LocalInvocationIndex;
	uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
	sh_bins[tid] = 0u;
	sh_bins[tid + 128u] = 0u;
	if (tid == 0u) { sh_pair_sum = 0u; }
	barrier();
	for (uint k = 0u; k < 4u; ++k) {
		uint idx = (wg * 512u + k * 128u + tid) & 4095u;
		uint w = h.words[idx];
		uint b = (w ^ (w >> 8u) ^ (k * 37u)) & 255u;
		uint prev = atomicAdd(sh_bins[b], 1u);
		atomicAdd(sh_pair_sum, prev);
	}
	memoryBarrierShared();
	barrier();
	uint c0 = sh_bins[tid];
	uint c1 = sh_bins[tid + 128u];
	if (c0 > 0u) { atomicAdd(h.bins[tid], c0); }
	if (c1 > 0u) { atomicAdd(h.bins[tid + 128u], c1); }
	if (tid == 0u) { atomicAdd(h.bins[256], sh_pair_sum); }
}`
		ms, mo, ok := compile_both(t, "histogram", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			words := make([]u32, 4096, context.temp_allocator)
			for &w, i in words { w = u32(i * 1103515245 + 12345) }
			bins_sd := make([]u32, 257, context.temp_allocator)
			bins_op := make([]u32, 257, context.temp_allocator)
			run_compute(&ms.program, nil, {4, 2, 1}, &scratch, {buffers = {words, bins_sd}})
			P :: struct { words, bins: u64 }
			pp := P{0x1000_0000, 0x2000_0000}
			Ctx :: struct { orig, buf: []u32 }
			ctx := Ctx{bins_sd, bins_op}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&pp, size_of(pp)), {4, 2, 1},
				{spans = {{pp.words, slice.to_bytes(words)}, {pp.bins, slice.to_bytes(bins_op)}}},
				"histogram",
				proc(u: rawptr) { slice.zero((^Ctx)(u).buf) },
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.buf, c.orig), "histogram %s mismatch", eng)
				}, &ctx)
		}
	}

	// 4. downsample (oplat rgba8 storage images + texture2D texelFetch + pointer out32 + layout-less writeonly image2D helper)
	{
		oplat_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push DownPush {
	texture2D src8;
	texture2D src16;
	texture2D src32;
	layout(rgba8) image2D rw8;
	layout(rgba8) writeonly image2D dst8;
	writeonly vec4* out32;
	float uScale;
} d;
ivec2 clamp_coord(ivec2 p, ivec2 hi) { return clamp(p, ivec2(0), hi); }
void write_out8(writeonly highp image2D im, ivec2 q, vec4 v) { imageStore(im, q, clamp(v, vec4(0.0), vec4(1.0))); }
void main() {
	ivec2 out_size = imageSize(d.dst8);
	ivec2 q = ivec2(gl_GlobalInvocationID.xy);
	if (q.x >= out_size.x || q.y >= out_size.y) { return; }
	ivec2 hi8 = textureSize(d.src8, 0) - ivec2(1);
	ivec2 p = q * 2;
	vec4 box = (texelFetch(d.src8, clamp_coord(p, hi8), 0)
	          + texelFetch(d.src8, clamp_coord(p + ivec2(1, 0), hi8), 0)
	          + texelFetch(d.src8, clamp_coord(p + ivec2(0, 1), hi8), 0)
	          + texelFetch(d.src8, clamp_coord(p + ivec2(1, 1), hi8), 0)) * 0.25;
	ivec2 hi16 = textureSize(d.src16, 0) - ivec2(1);
	vec4 h16 = texelFetch(d.src16, clamp_coord(p, hi16), 0);
	ivec2 hi32 = textureSize(d.src32, 0) - ivec2(1);
	vec4 h32 = texelFetch(d.src32, clamp_coord(p, hi32), 0);
	vec4 prev8 = imageLoad(d.rw8, q);
	float luma = clamp(dot(box.rgb, vec3(0.25, 0.5, 0.25)) * 0.25, 0.0, 0.5);
	imageStore(d.rw8, q, clamp(prev8 + vec4(luma, 0.125, 0.25, 1.0), vec4(0.0), vec4(1.0)));
	vec4 combined = box * d.uScale + h16 * 0.25 + h32 * 0.125;
	d.out32[q.y * out_size.x + q.x] = combined + prev8;
	write_out8(d.dst8, q, box * 0.75 + h16 * 0.125);
}`
		mo, errs, ok := compile(oplat_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok, "downsample compile: %s", format_errors(errs, context.temp_allocator))
		defer destroy(mo)
		if ok {
			expect_spirv_v13(t, "r4_downsample", mo.spirv)
			SW, SH :: 8, 8
			DW, DH :: 4, 4
			src8_px := make([]u8, SW * SH * 4, context.temp_allocator)
			for &v, i in src8_px { v = u8((i * 29 + 11) & 0xFF) }
			src16_px := make([]u16, SW * SH * 4, context.temp_allocator)
			for &v, i in src16_px { v = f32_to_f16(f32(i % 13) * 0.125) }
			src32_fl := make([][4]f32, SW * SH, context.temp_allocator)
			for &v, i in src32_fl { v = {f32(i) * 0.03125, 0.5, -0.25, 1.0} }

			rw8_op := make([]u8, DW * DH * 4, context.temp_allocator)
			dst8_op := make([]u8, DW * DH * 4, context.temp_allocator)
			out32_op := make([]u32, DW * DH * 4, context.temp_allocator)
			s16_bytes := slice.to_bytes(src16_px)

			D_Push :: struct { src8, src16, src32, rw8, dst8: u32, _pad: u32, out32: u64, scale: f32 }
			dp := D_Push{0, 1, 2, 0, 1, 0, 0x1000_0000, 1.25}
			Ctx :: struct {
				rw8, dst8: []u8,
				out32:     []u32,
				first:     [3][]u8,
				has_ref:   bool,
			}
			ctx := Ctx{
				rw8 = rw8_op, dst8 = dst8_op, out32 = out32_op,
				first = {
					make([]u8, DW * DH * 4, context.temp_allocator),
					make([]u8, DW * DH * 4, context.temp_allocator),
					make([]u8, DW * DH * 16, context.temp_allocator),
				},
			}
			opts := Run_Options{
				textures = {
					{format = .Rgba8, pixels = src8_px, width = SW, height = SH},
					{format = .Rgba16f, pixels = s16_bytes, width = SW, height = SH},
					channel_image(src32_fl, SW, SH),
				},
				images = {
					{data = rw8_op, width = DW, height = DH, format = .Rgba8},
					{data = dst8_op, width = DW, height = DH, format = .Rgba8},
				},
				spans = {{base = dp.out32, bytes = slice.to_bytes(out32_op)}},
			}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&dp, size_of(dp)), {1, 1, 1}, opts, "downsample",
				proc(u: rawptr) {
					c := (^Ctx)(u)
					for &b, i in c.rw8 { b = u8((i * 17 + 3) & 0x7F) }
					slice.zero(c.dst8)
					slice.zero(c.out32)
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					o32b := slice.to_bytes(c.out32)
					if !c.has_ref {
						copy(c.first[0], c.rw8)
						copy(c.first[1], c.dst8)
						copy(c.first[2], o32b)
						c.has_ref = true
					} else {
						testing.expectf(t, slice.equal(c.rw8, c.first[0]), "downsample %s rw8 mismatch", eng)
						testing.expectf(t, slice.equal(c.dst8, c.first[1]), "downsample %s dst8 mismatch", eng)
						testing.expectf(t, slice.equal(o32b, c.first[2]), "downsample %s out32 mismatch", eng)
					}
					// Non-zero sanity checks on written texels and pointer output.
					testing.expectf(t, c.rw8[3] == 255, "downsample %s rw8 alpha=%d", eng, c.rw8[3])
					out_fl := slice.reinterpret([]f32, o32b)
					testing.expectf(t, out_fl[3] > 0.5, "downsample %s out32[0].a=%v", eng, out_fl[3])
				}, &ctx)
		}
	}

	// 5. resample.comp (textureSize, texelFetch, textureLod, textureGrad -> uint* tapCounts, writeonly vec4* outColor)
	{
		sdl_src := #load("testdata/resample.comp", string)
		oplat_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push ResamplePush {
	texture2D uTex;
	sampler uSmp;
	ivec2 size;
	uint* tapCounts;
	writeonly vec4* outColor;
} r;
void main() {
	ivec2 sz = r.size;
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (p.x >= sz.x || p.y >= sz.y) { return; }
	ivec2 tsz = textureSize(r.uTex, 0);
	vec2 uv = (vec2(p) + vec2(0.5)) / vec2(sz);
	vec4 base = texelFetch(r.uTex, ivec2(p.x % tsz.x, p.y % tsz.y), 0);
	vec4 mip1 = textureLod(r.uTex, r.uSmp, uv, 1.0);
	float step_uv = ((p.x + p.y) & 1) == 0 ? (2.0 / float(tsz.x)) : (4.0 / float(tsz.x));
	vec4 grad = textureGrad(r.uTex, r.uSmp, uv, vec2(step_uv, 0.0), vec2(0.0, step_uv));
	int idx = p.y * sz.x + p.x;
	uint prev = r.tapCounts[idx];
	r.tapCounts[idx] = prev + 3u;
	r.outColor[idx] = (base + mip1 + grad) / 3.0;
}`
		ms, mo, ok := compile_both(t, "resample", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			TW, TH :: 8, 8
			l0 := make([]u8, TW * TH * 4, context.temp_allocator)
			for &v, i in l0 { v = u8((i * 19 + 5) & 0xFF) }
			l1 := make([]u8, (TW / 2) * (TH / 2) * 4, context.temp_allocator)
			for &v, i in l1 { v = u8((i * 37 + 9) & 0xFF) }
			lvls := [1]Channel_Level{{texels = l1, width = TW / 2, height = TH / 2}}
			timg := Channel_Image{format = .Rgba8, pixels = l0, width = TW, height = TH, levels = lvls[:], filter = .Linear, wrap = {.Clamp, .Clamp}}

			tap_sd := make([]u8, TW * TH * 4, context.temp_allocator)
			out_sd := make([]u8, TW * TH * 16, context.temp_allocator)
			tap_op := slice.to_bytes(make([]u32, TW * TH, context.temp_allocator))
			out_op := slice.to_bytes(make([]u32, TW * TH * 4, context.temp_allocator))
			run_compute(&ms.program, nil, {1, 1, 1}, &scratch, {
				channel_images = {0 = timg},
				images = {
					{data = tap_sd, width = TW, height = TH, format = .R32ui},
					{data = out_sd, width = TW, height = TH, format = .Rgba32f},
				},
			})
			R_Push :: struct { uTex, uSmp: u32, size: [2]i32, tapCounts, outColor: u64 }
			rp := R_Push{0, 0, {TW, TH}, 0x1000_0000, 0x2000_0000}
			Ctx :: struct { t_sd, o_sd, t_op, o_op: []u8 }
			ctx := Ctx{tap_sd, out_sd, tap_op, out_op}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&rp, size_of(rp)), {1, 1, 1},
				{
					textures = {timg},
					samplers = OPLAT_SAMPLERS[:],
					spans    = {{base = rp.tapCounts, bytes = tap_op}, {base = rp.outColor, bytes = out_op}},
				},
				"resample",
				proc(u: rawptr) { c := (^Ctx)(u); slice.zero(c.t_op); slice.zero(c.o_op) },
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.t_op, c.t_sd), "resample %s tapCounts mismatch", eng)
					testing.expectf(t, slice.equal(c.o_op, c.o_sd), "resample %s outColor mismatch", eng)
				}, &ctx)
		}
	}

	// 6. nv12.comp (main case: RGBA-to-NV12 ported to texture2D + texelFetch + writeonly uint* + push values)
	{
		sdl_src := #load("testdata/nv12.comp", string)
		oplat_src := #load("testdata/oplat/nv12.comp", string)
		ms, mo, ok := compile_both(t, "nv12", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			W, H :: 34, 18
			SRC_STRIDE :: W * 4 + 12
			Y_STRIDE :: 40
			CHROMA_OFFSET :: Y_STRIDE * H
			OUT_WORDS :: (CHROMA_OFFSET + Y_STRIDE * (H / 2)) / 4
			rgba := make([]u8, SRC_STRIDE * H, context.temp_allocator)
			for y in 0 ..< H {
				row := rgba[y * SRC_STRIDE:]
				for x in 0 ..< W {
					row[x * 4 + 0] = u8((x * 37 + y * 13 + 7) & 0xff)
					row[x * 4 + 1] = u8((x * 19 + y * 53 + 101) & 0xff)
					row[x * 4 + 2] = u8((x * 71 + y * 29 + 211) & 0xff)
					row[x * 4 + 3] = 255
				}
			}
			Nv12_Push :: struct {
				source:      u32,
				destination: u64,
				ky, ku, kv:  [4]i32,
				size:        [4]u32,
			}
			// Also test Odin layout assertions against reflection for nv12 push block.
			testing.expect_value(t, mo.push.size, size_of(Nv12_Push))
			testing.expect_value(t, mo.push.align, align_of(Nv12_Push))
			asserts := format_odin_asserts(mo, context.temp_allocator)
			testing.expect(t, strings.contains(asserts, fmt.tprintf("#assert(size_of(Nv12Push) == %d)", size_of(Nv12_Push))), asserts)

			ky := [4]i32{12000, 40300, 4100, (16 << 16) + (1 << 15)}
			ku := [4]i32{-6500, -21800, 28300, (128 << 18) + (1 << 17)}
			kv := [4]i32{28300, -25700, -2600, 255}
			sz := [4]u32{W, H, Y_STRIDE, CHROMA_OFFSET}

			ub := make([]u8, ms.block_size, context.temp_allocator)
			copy(ub[0:16], slice.to_bytes(ky[:]))
			copy(ub[16:32], slice.to_bytes(ku[:]))
			copy(ub[32:48], slice.to_bytes(kv[:]))
			copy(ub[48:64], slice.to_bytes(sz[:]))

			words_sd := make([]u32, OUT_WORDS, context.temp_allocator)
			words_op := make([]u32, OUT_WORDS, context.temp_allocator)
			groups := [3]int{((Y_STRIDE / 8) + 7) / 8, ((H / 2) + 7) / 8, 1}
			run_compute(&ms.program, ub, groups, &scratch, {
				images  = {{data = rgba, width = W, height = H, stride = SRC_STRIDE, format = .Rgba8}},
				buffers = {words_sd},
			})

			np := Nv12_Push{source = 0x0007_0000, destination = 0x3000_0000, ky = ky, ku = ku, kv = kv, size = sz}
			Ctx :: struct { orig, buf: []u32 }
			ctx := Ctx{words_sd, words_op}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&np, size_of(np)), groups,
				{
					textures = {{format = .Rgba8, pixels = rgba, width = W, height = H, stride = SRC_STRIDE}},
					spans    = {{base = np.destination, bytes = slice.to_bytes(words_op)}},
				},
				"nv12",
				proc(u: rawptr) {
					for &w in (^Ctx)(u).buf { w = 0xa5a5_5a5a }
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.buf, c.orig), "nv12 %s mismatch", eng)
				}, &ctx)
		}
	}

	// 7. tile_max.comp
	{
		sdl_src := #load("testdata/tile_max.comp", string)
		oplat_src := `#version 310 es
layout(local_size_x = 16, local_size_y = 16) in;
push TilePush {
	readonly vec4* samples;
	writeonly vec4* tile_max;
} t;
shared vec4 sh_tile[256];
vec4 pick_max(vec4 a, vec4 b) {
	if (b.w > a.w) { return b; }
	if (b.w < a.w) { return a; }
	if (b.x != a.x) { return b.x > a.x ? b : a; }
	if (b.y != a.y) { return b.y > a.y ? b : a; }
	return b.z > a.z ? b : a;
}
void main() {
	uint tid = gl_LocalInvocationIndex;
	uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
	uint idx = (wg * 256u + tid) & 1023u;
	vec4 s = t.samples[idx];
	float score = dot(s.xy, s.xy) + abs(s.z) * 0.25;
	sh_tile[tid] = vec4(s.xyz, score);
	barrier();
	for (uint step = 128u; step > 0u; step >>= 1u) {
		if (tid < step) { sh_tile[tid] = pick_max(sh_tile[tid], sh_tile[tid + step]); }
		barrier();
	}
	if (tid == 0u) { t.tile_max[wg] = sh_tile[0]; }
}`
		ms, mo, ok := compile_both(t, "tile_max", sdl_src, oplat_src)
		defer destroy(ms); defer destroy(mo)
		if ok {
			samples := make([]u32, 1024 * 4, context.temp_allocator)
			for &w, i in samples { w = transmute(u32)(f32((i * 17 % 41) - 20) * 0.125) }
			dst_sd := make([]u32, 4 * 4, context.temp_allocator)
			dst_op := make([]u32, 4 * 4, context.temp_allocator)
			run_compute(&ms.program, nil, {2, 2, 1}, &scratch, {buffers = {samples, dst_sd}})
			P :: struct { samples, tile_max: u64 }
			pp := P{0x1000_0000, 0x2000_0000}
			Ctx :: struct { orig, buf: []u32 }
			ctx := Ctx{dst_sd, dst_op}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&pp, size_of(pp)), {2, 2, 1},
				{spans = {{pp.samples, slice.to_bytes(samples)}, {pp.tile_max, slice.to_bytes(dst_op)}}},
				"tile_max",
				proc(u: rawptr) { slice.zero((^Ctx)(u).buf) },
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.buf, c.orig), "tile_max %s mismatch", eng)
				}, &ctx)
		}
	}

	// 8. atomics.comp (all 8 atomic ops on int and uint)
	{
		sdl_src := #load("testdata/atomics.comp", string)
		oplat_src, _ := strings.replace_all(sdl_src, "layout(local_size_x = 16, local_size_y = 8) in;\n", `layout(local_size_x = 16, local_size_y = 8) in;
push AtomPush {
	int* iwords;
	uint* uwords;
} ap;
`, context.temp_allocator)
		// Strip buffer declarations and rewrite ibuf.words -> ap.iwords, ubuf.words -> ap.uwords.
		s1, _ := strings.replace_all(oplat_src, "buffer IntBuf {\n    int words[];\n} ibuf;\n\nbuffer UintBuf {\n    uint words[];\n} ubuf;\n", "", context.temp_allocator)
		s2, _ := strings.replace_all(s1, "ibuf.words", "ap.iwords", context.temp_allocator)
		s3, _ := strings.replace_all(s2, "ubuf.words", "ap.uwords", context.temp_allocator)
		ms, mo, ok := compile_both(t, "atomics", sdl_src, s3)
		defer destroy(ms); defer destroy(mo)
		if ok {
			N :: 2048
			isd := make([]u32, N, context.temp_allocator)
			usd := make([]u32, N, context.temp_allocator)
			iop := make([]u32, N, context.temp_allocator)
			uop := make([]u32, N, context.temp_allocator)
			init_atom := proc(ib, ub: []u32) {
				slice.zero(ib); slice.zero(ub)
				ib[1] = 0x7fff_ffff
				ub[1] = 0xffff_ffff
				ib[3] = transmute(u32)i32(-1)
				ub[3] = 0xffff_ffff
			}
			init_atom(isd, usd)
			run_compute(&ms.program, nil, {4, 1, 1}, &scratch, {buffers = {isd, usd}})
			P :: struct { iwords, uwords: u64 }
			pp := P{0x1000_0000, 0x2000_0000}
			Ctx :: struct { isd, usd, iop, uop: []u32 }
			ctx := Ctx{isd, usd, iop, uop}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&pp, size_of(pp)), {4, 1, 1},
				{spans = {{pp.iwords, slice.to_bytes(iop)}, {pp.uwords, slice.to_bytes(uop)}}},
				"atomics",
				proc(u: rawptr) {
					c := (^Ctx)(u)
					slice.zero(c.iop); slice.zero(c.uop)
					c.iop[1] = 0x7fff_ffff
					c.uop[1] = 0xffff_ffff
					c.iop[3] = transmute(u32)i32(-1)
					c.uop[3] = 0xffff_ffff
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					testing.expectf(t, slice.equal(c.iop, c.isd), "atomics %s iwords mismatch", eng)
					testing.expectf(t, slice.equal(c.uop, c.usd), "atomics %s uwords mismatch", eng)
				}, &ctx)
		}
	}

	// 9. image_war (rgba8 RW WAR stress)
	{
		oplat_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push WarPush {
	layout(rgba8) highp image2D ui;
	writeonly uint* w;
} wp;
void main() {
	ivec2 sz = imageSize(wp.ui);
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (p.x >= sz.x || p.y >= sz.y) { return; }
	uint acc = 0u;
	for (int k = 0; k < 16; ++k) {
		uint v = (uint(k) * 7u + 1u) & 255u;
		imageStore(wp.ui, p, vec4(float(v) / 255.0, 0.0, 0.0, 1.0));
		uint got = uint(round(imageLoad(wp.ui, p).x * 255.0));
		acc = acc * 31u + got;
	}
	wp.w[p.y * sz.x + p.x] = acc;
}`
		mo, errs, ok := compile(oplat_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok, "image_war compile: %s", format_errors(errs, context.temp_allocator))
		defer destroy(mo)
		if ok {
			expect_spirv_v13(t, "r4_image_war", mo.spirv)
			want_acc: u32 = 0
			for k in 0 ..< 16 {
				v := u32((k * 7 + 1) & 255)
				want_acc = want_acc * 31 + v
			}
			im_op := make([]u8, 16 * 16 * 4, context.temp_allocator)
			w_op := make([]u32, 16 * 16, context.temp_allocator)
			P :: struct { ui: u32, w: u64 }
			pp := P{ui = 0, w = 0x1000_0000}
			Ctx :: struct { im_op: []u8, w_op: []u32, want: u32 }
			ctx := Ctx{im_op, w_op, want_acc}
			run_compute_both_engines(t, &mo.program, slice.bytes_from_ptr(&pp, size_of(pp)), {2, 2, 1},
				{
					images = {{data = im_op, width = 16, height = 16, format = .Rgba8}},
					spans  = {{base = pp.w, bytes = slice.to_bytes(w_op)}},
				},
				"image_war",
				proc(u: rawptr) { c := (^Ctx)(u); slice.zero(c.im_op); slice.zero(c.w_op) },
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					for v, idx in c.w_op {
						testing.expectf(t, v == c.want, "image_war %s w[%d]=%d, want %d", eng, idx, v, c.want)
					}
					for idx in 0 ..< 16 * 16 {
						testing.expectf(t, c.im_op[idx * 4] == u8((15 * 7 + 1) & 255), "image_war %s im[%d].r=%d", eng, idx, c.im_op[idx * 4])
					}
				}, &ctx)
		}
	}
}

@(test)
test_oplat_rung4_edge_cases_and_threads :: proc(t: ^testing.T) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	// 1. Out-of-bounds, null, and unresolved span writes are dropped (sentinel intact).
	{
		src := `#version 310 es
layout(local_size_x = 32) in;
push P {
	writeonly uint* a;
	writeonly uint* nullp;
	writeonly uint* badp;
} p;
void main() {
	uint i = gl_GlobalInvocationID.x;
	p.a[i] = i + 100u;
	p.nullp[i] = 0xBADu;
	p.badp[i] = 0xBADu;
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok, "oob span compile: %s", format_errors(errs, context.temp_allocator))
		defer destroy(m)
		if ok {
			backing := make([]u32, 64, context.temp_allocator)
			P :: struct { a, nullp, badp: u64 }
			pp := P{a = 0x1000_0000, nullp = 0, badp = 0x9999_0000}
			Ctx :: struct { backing: []u32 }
			ctx := Ctx{backing}
			run_compute_both_engines(t, &m.program, slice.bytes_from_ptr(&pp, size_of(pp)), {1, 1, 1},
				{spans = {{base = pp.a, bytes = slice.to_bytes(backing[:16])}}},
				"oob span",
				proc(u: rawptr) {
					for &w in (^Ctx)(u).backing { w = 0xDEAD_BEEF }
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					b := (^Ctx)(u).backing
					for i in 0 ..< 16 {
						testing.expectf(t, b[i] == u32(100 + i), "%s in-bounds[%d]=%d", eng, i, b[i])
					}
					for i in 16 ..< 64 {
						testing.expectf(t, b[i] == 0xDEAD_BEEF, "%s sentinel[%d]=0x%x mutated!", eng, i, b[i])
					}
				}, &ctx)
		}
	}

	// 2. rgba8 storage images (RW + WO) + generation bits + memoryBarrierImage + empty/out-of-range slots.
	{
		src2 := `#version 310 es
layout(local_size_x = 4) in;
push P {
	layout(rgba8) image2D i8_rw;
	layout(rgba8) writeonly image2D i8_wo;
	layout(rgba8) image2D empty_im;
	layout(rgba8) image2D oob_im;
	vec4* out_vecs;
} p;
void main() {
	int x = int(gl_GlobalInvocationID.x);
	ivec2 q = ivec2(x, 0);
	imageStore(p.i8_rw, q, vec4(float(x) / 3.0, 0.5, 0.25, 1.0));
	imageStore(p.i8_wo, q, vec4(0.25, float(x) / 3.0, 0.75, 1.0));
	imageStore(p.empty_im, q, vec4(1.0));
	imageStore(p.oob_im, q, vec4(1.0));
	memoryBarrierImage();
	barrier();
	vec4 v8 = imageLoad(p.i8_rw, q);
	vec4 ve = imageLoad(p.empty_im, q);
	vec4 vo = imageLoad(p.oob_im, q);
	ivec2 se = imageSize(p.empty_im);
	ivec2 so = imageSize(p.oob_im);
	p.out_vecs[x * 4 + 0] = v8;
	p.out_vecs[x * 4 + 1] = vec4(imageSize(p.i8_wo), 0, 0);
	p.out_vecs[x * 4 + 2] = ve + vo;
	p.out_vecs[x * 4 + 3] = vec4(ivec4(se, so));
}`
		m, errs, ok := compile(src2, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok, "rgba8 edge cases compile: %s", format_errors(errs, context.temp_allocator))
		defer destroy(m)
		if ok {
			expect_spirv_v13(t, "r4_rgba8_edges", m.spirv)
			b8_rw := make([]u8, 4 * 4, context.temp_allocator)
			b8_wo := make([]u8, 4 * 4, context.temp_allocator)
			out_v := make([]u32, 16 * 4, context.temp_allocator)
			P :: struct {
				i8_rw, i8_wo, empty_im, oob_im: u32,
				out_vecs:                       u64,
			}
			// Set upper 16 generation bits on handles to test & 0xFFFF masking.
			pp := P{
				i8_rw    = 0xAA01_0000,
				i8_wo    = 0xBB02_0001,
				empty_im = 0x1111_0002,
				oob_im   = 0x2222_0099,
				out_vecs = 0x2000_0000,
			}
			opts := Run_Options{
				images = {
					0 = {data = b8_rw, width = 4, height = 1, format = .Rgba8},
					1 = {data = b8_wo, width = 4, height = 1, format = .Rgba8},
					2 = {}, // empty slot
				},
				spans = {{pp.out_vecs, slice.to_bytes(out_v)}},
			}
			Ctx :: struct { imgs: [2][]u8, ov: []u32 }
			ctx := Ctx{{b8_rw, b8_wo}, out_v}
			run_compute_both_engines(t, &m.program, slice.bytes_from_ptr(&pp, size_of(pp)), {1, 1, 1}, opts, "rgba8 edges",
				proc(u: rawptr) {
					c := (^Ctx)(u)
					for k in 0 ..< 2 { slice.zero(c.imgs[k]) }
					slice.zero(c.ov)
				},
				proc(t: ^testing.T, eng: string, u: rawptr) {
					c := (^Ctx)(u)
					vecs := slice.reinterpret([][4]f32, c.ov)
					for x in 0 ..< 4 {
						// Empty & oob imageLoad = 0, imageSize = (0, 0)
						testing.expectf(t, vecs[x * 4 + 1] == [4]f32{4, 1, 0, 0}, "%s i8_wo size=%v", eng, vecs[x * 4 + 1])
						testing.expectf(t, vecs[x * 4 + 2] == [4]f32{0, 0, 0, 0}, "%s empty/oob load=%v", eng, vecs[x * 4 + 2])
						testing.expectf(t, vecs[x * 4 + 3] == [4]f32{0, 0, 0, 0}, "%s empty/oob size=%v", eng, vecs[x * 4 + 3])
						testing.expectf(t, math.abs(vecs[x * 4 + 0][0] - f32(x) / 3.0) < 0.01, "%s i8_rw.r=%v", eng, vecs[x * 4 + 0])
						testing.expectf(t, c.imgs[1][x * 4 + 2] == 191, "%s i8_wo[%d].b=%d", eng, x, c.imgs[1][x * 4 + 2])
					}
				}, &ctx)
		}
	}

	// 3. Multi-threaded atomicAdd histogram (local_size_x = 8 so JIT compiles and both engines run concurrently).
	{
		src := `#version 310 es
layout(local_size_x = 8) in;
push Hist { uint* bins; uint count; } h;
void main() {
	uint id = gl_GlobalInvocationID.x;
	for (uint k = 0u; k < h.count; ++k) {
		atomicAdd(h.bins[(id + k) & 7u], 1u);
	}
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
		testing.expectf(t, ok, "mt hist compile: %s", format_errors(errs, context.temp_allocator))
		defer destroy(m)
		if ok {
			GROUPS :: 512
			ITERS :: 32
			N_THREADS :: 4
			P :: struct { bins: u64, count: u32 }
			bins: [8]u32
			pp := P{bins = 0x5000_0000, count = ITERS}
			pbytes := slice.bytes_from_ptr(&pp, size_of(pp))
			Worker :: struct {
				prog:  ^Program,
				pbytes: []u8,
				opts:  Run_Options,
				first: int,
				count: int,
			}
			run_mt :: proc(t: ^testing.T, eng: string, prog: ^Program, pbytes: []u8, bins: []u32) {
				slice.zero(bins)
				opts := Run_Options{spans = {{base = 0x5000_0000, bytes = slice.to_bytes(bins)}}}
				workers: [N_THREADS]Worker
				threads: [N_THREADS]^thread.Thread
				per := GROUPS / N_THREADS
				for i in 0 ..< N_THREADS {
					workers[i] = {prog, pbytes, opts, i * per, per}
					threads[i] = thread.create_and_start_with_data(&workers[i], proc(raw: rawptr) {
						w := (^Worker)(raw)
						s: Scratch
						defer scratch_destroy(&s)
						run_compute(w.prog, w.pbytes, {GROUPS, 1, 1}, &s, w.opts, w.first, w.count)
					})
				}
				thread.join_multiple(..threads[:])
				for th in threads {
					thread.destroy(th)
				}
				want_per_bin := u32((GROUPS * 8 * ITERS) / 8)
				for b, bi in bins {
					testing.expectf(t, b == want_per_bin, "%s mt hist bin[%d]=%d, want %d", eng, bi, b, want_per_bin)
				}
			}
			expect_jit(t, &m.program, "r4 mt hist")
			run_mt(t, "jit", &m.program, pbytes, bins[:])
			sb, si := m.program.jit_body, m.program.jit_init
			m.program.jit_body, m.program.jit_init = nil, nil
			run_mt(t, "interp", &m.program, pbytes, bins[:])
			m.program.jit_body, m.program.jit_init = sb, si
		}
	}
}

when !ODIN_DISABLE_ASSERT {
	@(test)
	test_sdl_gpu_image_format_mismatch :: proc(t: ^testing.T) {
		p := Program{
			stage         = .Compute,
			layout        = .Sdl_Gpu,
			image_formats = {.Rgba8},
		}
		scratch := Scratch{}
		buf: [16]u8
		testing.expect_assert_message(t, "oksl: Storage_Image.format does not match shader declaration")
		run_compute(&p, nil, {1, 1, 1}, &scratch, {
			images = {{data = buf[:], width = 2, height = 2, format = .R32f}},
		})
	}
}

@(test)
test_oplat_rung4_group_size_assert_and_shipped_storage_image :: proc(t: ^testing.T) {
	// Item 8: shipped testdata/oplat/storage_image.comp compiles, runs identically on JIT & interpreter, and emits group size assert.
	src := #load("testdata/oplat/storage_image.comp", string)
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok, "storage_image.comp compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}
	expect_spirv_v13(t, "r4_shipped_storage_image", m.spirv)
	// Verify storage-image-only shader masks handle with & 0xFFFF in SPIR-V and MSL.
	has_img_mask := false
	u32_id := u32(0)
	consts_u32 := make(map[u32]u32, 8, context.temp_allocator)
	for i := 5; i < len(m.spirv); {
		wc := int(m.spirv[i] >> 16)
		op := Op(m.spirv[i] & 0xffff)
		if wc <= 0 || i + wc > len(m.spirv) {
			break
		}
		if op == .Type_Int && wc >= 4 && m.spirv[i + 2] == 32 && m.spirv[i + 3] == 0 {
			u32_id = m.spirv[i + 1]
		} else if op == .Constant && wc >= 4 && m.spirv[i + 1] == u32_id {
			consts_u32[m.spirv[i + 2]] = m.spirv[i + 3]
		} else if op == .Bitwise_And && wc >= 5 {
			if val, ok_c := consts_u32[m.spirv[i + 4]]; ok_c && val == 0xFFFF {
				has_img_mask = true
			}
		}
		i += wc
	}
	testing.expect(t, has_img_mask, "storage_image.comp missing 0xFFFF handle mask in SPIR-V")
	testing.expect(t, strings.contains(m.msl, "tables.img2d_w[(u.ok_dst) & 0xFFFFu].t"), "storage_image.comp missing & 0xFFFFu mask in MSL")
	asserts := format_odin_asserts(m, context.temp_allocator)
	testing.expect(t, strings.contains(asserts, "#assert(StorageImageFill_GROUP_SIZE == [3]u32{8, 8, 1})"), asserts)

	// Fragment shaders must NOT emit _GROUP_SIZE.
	fsrc := `#version 300 es
precision highp float;
push Frag { float v; } f;
out vec4 c; void main() { c = vec4(f.v); }`
	fm, _, fok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(fm)
	if fok {
		fasserts := format_odin_asserts(fm, context.temp_allocator)
		testing.expect(t, !strings.contains(fasserts, "_GROUP_SIZE"), fasserts)
	}

	Fill_Push :: struct {
		dst:  u32,
		size: [2]u32,
		tint: [4]f32,
	}
	fp := Fill_Push{dst = 0x0002_0000, size = {8, 8}, tint = {1, 0.5, 0.25, 1}}
	px := make([]u8, 8 * 8 * 4, context.temp_allocator)
	Ctx :: struct { px: []u8 }
	ctx := Ctx{px}
	run_compute_both_engines(t, &m.program, slice.bytes_from_ptr(&fp, size_of(fp)), {1, 1, 1},
		{images = {{data = px, width = 8, height = 8, format = .Rgba8}}},
		"shipped storage_image.comp",
		proc(u: rawptr) { slice.zero((^Ctx)(u).px) },
		proc(t: ^testing.T, eng: string, u: rawptr) {
			b := (^Ctx)(u).px
			// Pixel (0, 0): uv = (0.5/8, 0.5/8) = (0.0625, 0.0625), tint = (1, 0.5, 0.25, 1)
			// -> (0.0625, 0.03125, 0.25, 1.0) -> (16, 8, 64, 255)
			testing.expectf(t, b[0] == 16 && b[1] == 8 && b[2] == 64 && b[3] == 255, "%s px(0,0)=%v", eng, b[:4])
			// Pixel (7, 7): uv = (7.5/8, 7.5/8) = (0.9375, 0.9375), tint = (1, 0.5, 0.25, 1)
			off := (7 * 8 + 7) * 4
			testing.expectf(t, b[off + 0] == 239 && b[off + 1] == 120 && b[off + 2] == 64 && b[off + 3] == 255, "%s px(7,7)=%v", eng, b[off:off + 4])
		}, &ctx)

	// Item 9: verify `#assert(<Block>_GROUP_SIZE == [3]u32{8, 8, 1})` passes when matching and fails with "Compile time assertion" on mismatch.
	if _, _, _, verr := os.process_exec({command = {"odin", "version"}}, context.temp_allocator); verr == nil {
		dir := os.temp_directory(context.temp_allocator) or_else "/tmp"
		pid := os.get_pid()
		good_path := fmt.tprintf("%s/oksl_gsize_good_%d.odin", dir, pid)
		bad_path := fmt.tprintf("%s/oksl_gsize_bad_%d.odin", dir, pid)
		header := "package check_gsize\nStorageImageFill :: struct { dst: u32, size: [2]u32, tint: [4]f32 }\nmain :: proc() {}\n"
		_ = os.write_entire_file(good_path, transmute([]u8)fmt.tprintf("%sStorageImageFill_GROUP_SIZE :: [3]u32{{8, 8, 1}}\n%s", header, asserts))
		_ = os.write_entire_file(bad_path, transmute([]u8)fmt.tprintf("%sStorageImageFill_GROUP_SIZE :: [3]u32{{8, 4, 1}}\n%s", header, asserts))
		defer {
			os.remove(good_path)
			os.remove(bad_path)
		}
		gs, gout, gerr, ge := os.process_exec({command = {"odin", "check", good_path, "-file", "-vet", "-strict-style"}}, context.temp_allocator)
		testing.expectf(t, ge == nil && gs.exit_code == 0, "matching group size assert failed: %s%s", gout, gerr)

		bs, bout, berr, be := os.process_exec({command = {"odin", "check", bad_path, "-file", "-vet", "-strict-style"}}, context.temp_allocator)
		combined := fmt.tprintf("%s%s", bout, berr)
		testing.expectf(t, be == nil && bs.exit_code != 0 && strings.contains(combined, "Compile time assertion"), "mismatched group size assert did not fail properly (exit=%d): %s", bs.exit_code, combined)
	}
}

@(test)
test_oplat_part_a_layout_oracle :: proc(t: ^testing.T) {
	// Pointee struct with mat2, mat3, mat4 after float, vec3, vec2, plus direct mat4*,
	// plus mat4 shadow[4] and mat3 m[2] in both a pointee struct and a push block.
	PointeeMats :: struct {
		f:  f32,
		m2: matrix[2, 2]f32,
		v3: [3]f32,
		m3: matrix[3, 3]f32,
		v2: [2]f32,
		m4: matrix[4, 4]f32,
	}
	PointeeMatArrays :: struct {
		tag:    u32,
		shadow: [4]matrix[4, 4]f32,
		m:      [2]matrix[3, 3]f32,
	}
	PushPointees :: struct {
		mats:   u64,
		direct: u64,
		arrays: u64,
		k:      i32,
	}

	src1 := `#version 300 es
precision highp float;
struct PointeeMats {
	float f;
	mat2  m2;
	vec3  v3;
	mat3  m3;
	vec2  v2;
	mat4  m4;
};
struct PointeeMatArrays {
	uint tag;
	mat4 shadow[4];
	mat3 m[2];
};
push PushPointees {
	readonly PointeeMats*      mats;
	readonly mat4*             direct;
	readonly PointeeMatArrays* arrays;
	int k;
} u;
out vec4 color;
void main() {
	PointeeMats pm = u.mats[0];
	mat4 dm = u.direct[0];
	PointeeMatArrays pa = u.arrays[0];
	vec4 r = pm.m4 * vec4(pm.m3 * pm.v3, 1.0) + dm * vec4(pm.m2 * pm.v2, pm.f, 1.0);
	vec3 a = pa.m[u.k & 1] * vec3(1.0);
	color = pa.shadow[u.k & 3] * r + vec4(a, float(pa.tag));
}`
	m1, errs1, ok1 := compile(src1, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok1, "PointeeMats compile: %s", format_errors(errs1, context.temp_allocator))
	defer destroy(m1)
	if ok1 {
		expect_spirv_v13(t, "part_a_pointee_mats", m1.spirv)
		s1, found1 := find_struct(m1, "PointeeMats")
		testing.expect(t, found1)
		if found1 {
			testing.expect_value(t, s1.size, size_of(PointeeMats))
			testing.expect_value(t, s1.align, align_of(PointeeMats))
			testing.expect_value(t, s1.fields[0].offset, int(offset_of(PointeeMats, f)))
			testing.expect_value(t, s1.fields[1].offset, int(offset_of(PointeeMats, m2)))
			testing.expect_value(t, s1.fields[2].offset, int(offset_of(PointeeMats, v3)))
			testing.expect_value(t, s1.fields[3].offset, int(offset_of(PointeeMats, m3)))
			testing.expect_value(t, s1.fields[4].offset, int(offset_of(PointeeMats, v2)))
			testing.expect_value(t, s1.fields[5].offset, int(offset_of(PointeeMats, m4)))
		}
		s2, found2 := find_struct(m1, "PointeeMatArrays")
		testing.expect(t, found2)
		if found2 {
			testing.expect_value(t, s2.size, size_of(PointeeMatArrays))
			testing.expect_value(t, s2.align, align_of(PointeeMatArrays))
			testing.expect_value(t, s2.fields[0].offset, int(offset_of(PointeeMatArrays, tag)))
			testing.expect_value(t, s2.fields[1].offset, int(offset_of(PointeeMatArrays, shadow)))
			testing.expect_value(t, s2.fields[2].offset, int(offset_of(PointeeMatArrays, m)))
		}
		testing.expect_value(t, m1.push.size, size_of(PushPointees))
		testing.expect_value(t, m1.push.align, align_of(PushPointees))

		asserts1 := format_odin_asserts(m1, context.temp_allocator)
		testing.expect(t, strings.contains(asserts1, fmt.tprintf("#assert(size_of(PointeeMats) == %d)", size_of(PointeeMats))), asserts1)
		testing.expect(t, strings.contains(asserts1, fmt.tprintf("#assert(offset_of(PointeeMats, m4) == %d)", offset_of(PointeeMats, m4))), asserts1)
		testing.expect(t, strings.contains(asserts1, fmt.tprintf("#assert(offset_of(PointeeMatArrays, shadow) == %d)", offset_of(PointeeMatArrays, shadow))), asserts1)
	}

	// Push-block arrays of square matrices (`mat3 m[2]` and `mat2 m2[2]` fit in 128 B; `mat4 m4[2]` is 128 B).
	PushMatArrays :: struct {
		f:  f32,
		m2: [2]matrix[2, 2]f32,
		m:  [2]matrix[3, 3]f32,
	}
	PushMat4Array :: struct {
		shadow: [2]matrix[4, 4]f32,
	}
	src2 := `#version 300 es
precision highp float;
push PushMatArrays {
	float f;
	mat2  m2[2];
	mat3  m[2];
} u;
out vec4 color;
void main() {
	vec3 a = u.m[int(u.f) & 1] * vec3(1.0, 2.0, 3.0);
	vec2 b = u.m2[1] * vec2(0.5, 1.5);
	color = vec4(a.x + b.x, a.y + b.y, a.z, u.f);
}`
	m2, errs2, ok2 := compile(src2, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok2, "PushMatArrays compile: %s", format_errors(errs2, context.temp_allocator))
	defer destroy(m2)
	if ok2 {
		expect_spirv_v13(t, "part_a_push_mat_arrays", m2.spirv)
		testing.expect_value(t, m2.push.size, size_of(PushMatArrays))
		testing.expect_value(t, m2.push.align, align_of(PushMatArrays))
		testing.expect_value(t, m2.push.fields[0].offset, int(offset_of(PushMatArrays, f)))
		testing.expect_value(t, m2.push.fields[1].offset, int(offset_of(PushMatArrays, m2)))
		testing.expect_value(t, m2.push.fields[2].offset, int(offset_of(PushMatArrays, m)))
		testing.expect_value(t, m2.push.fields[2].size, size_of([2]matrix[3, 3]f32))
	}

	src3 := `#version 300 es
precision highp float;
push PushMat4Array {
	mat4 shadow[2];
} u;
out vec4 color;
void main() {
	color = u.shadow[1] * vec4(1.0);
}`
	m3, errs3, ok3 := compile(src3, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok3, "PushMat4Array compile: %s", format_errors(errs3, context.temp_allocator))
	defer destroy(m3)
	if ok3 {
		expect_spirv_v13(t, "part_a_push_mat4_array", m3.spirv)
		testing.expect_value(t, m3.push.size, size_of(PushMat4Array))
		testing.expect_value(t, m3.push.align, align_of(PushMat4Array))
		testing.expect_value(t, m3.push.fields[0].offset, int(offset_of(PushMat4Array, shadow)))
	}
}

@(test)
test_oplat_part_a_diagnostics :: proc(t: ^testing.T) {
	Case :: struct {
		name:    string,
		src:     string,
		profile: Profile,
		stage:   Stage,
		want:    Error_Code,
	}
	cases := [?]Case{
		{
			"ptr to non-square matrix in struct array",
			`#version 300 es
precision highp float;
struct Bad { mat2x4 m[2]; };
push P { readonly Bad* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			.Glsl, .Fragment, .Push_Pointer_Element,
		},
		{
			"compute rw ptr to non-square matrix",
			`#version 310 es
layout(local_size_x = 1) in;
push P { mat3x2* p; } u;
void main() { u.p[0] = mat3x2(1.0); }`,
			.Glsl, .Compute, .Push_Pointer_Element,
		},
		{
			"push block array of non-square matrices",
			`#version 300 es
precision highp float;
push P { mat3x2 m[2]; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			.Glsl, .Fragment, .Push_Matrix_Shape,
		},
		{
			"fixed-rule non-square matrix uniform still diagnosed",
			`#version 300 es
precision highp float;
uniform mat2x3 u_m;
out vec4 c; void main() { c = vec4(u_m * vec2(1.0), 1.0); }`,
			.Glsl, .Fragment, .Oplat_Record_Type,
		},
	}
	for tc in cases {
		m, errs, ok := compile(tc.src, {profile = tc.profile, stage = tc.stage, layout = .Oplat})
		defer destroy(m)
		testing.expectf(t, !ok, "%s: expected error", tc.name)
		testing.expectf(t, has_error_code(errs, tc.want), "%s: want %v, got %s", tc.name, tc.want, format_errors(errs, context.temp_allocator))
	}
}

@(test)
test_oplat_part_a_cpu_and_compute_writes :: proc(t: ^testing.T) {
	// 1. Vertex shader pulling `Inst` per gl_InstanceID + reading `mat4 shadow[4]` and `mat3 m[2]`
	//    at dynamic indices from both a pointee struct and a push block.
	Inst :: struct {
		model:  matrix[4, 4]f32,
		normal: matrix[3, 3]f32,
		uv:     matrix[2, 2]f32,
		tint:   [4]f32,
	}
	VtxExtra :: struct {
		shadow: [4]matrix[4, 4]f32,
		m:      [2]matrix[3, 3]f32,
	}
	VertPush :: struct {
		inst:  u64,
		extra: u64,
		pm:    [2]matrix[3, 3]f32,
		pm2:   [2]matrix[2, 2]f32,
		idx:   i32,
	}
	vsrc := `#version 300 es
precision highp float;
struct Inst {
	mat4 model;
	mat3 normal;
	mat2 uv;
	vec4 tint;
};
struct VtxExtra {
	mat4 shadow[4];
	mat3 m[2];
};
push VertPush {
	readonly Inst*     inst;
	readonly VtxExtra* extra;
	mat3 pm[2];
	mat2 pm2[2];
	int  idx;
} d;
layout(location = 0) out vec4 v_norm_u;
layout(location = 1) out vec4 v_shadow_uv;
void main() {
	Inst ins = d.inst[gl_InstanceID];
	vec4 pos = ins.model * vec4(float(gl_VertexID) + 0.5, float(gl_InstanceID) - 0.25, 0.75, 1.0);
	int si = (d.idx + gl_VertexID) & 3;
	int mi = (d.idx + gl_InstanceID) & 1;
	pos = d.extra[0].shadow[si] * pos;
	gl_Position = pos;
	vec3 n = (ins.normal * d.extra[0].m[mi] * d.pm[mi]) * vec3(1.0, 2.0, -1.0);
	vec2 uvc = d.pm2[mi] * (ins.uv * vec2(0.5, 0.25));
	v_norm_u = vec4(n, uvc.x);
	v_shadow_uv = vec4(uvc.y, ins.tint.rgb + vec3(0.0)) + vec4(0.0, 0.0, 0.0, ins.tint.a);
}`
	mv, verrs, vok := compile(vsrc, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	testing.expectf(t, vok, "part_a vert compile: %s", format_errors(verrs, context.temp_allocator))
	defer destroy(mv)
	if !vok {
		return
	}
	expect_spirv_v13(t, "part_a_vert_inst", mv.spirv)
	expect_jit(t, &mv.program, "part_a_vert_inst")

	insts := [2]Inst{
		{
			model = matrix[4, 4]f32{
				1, 0, 0, 0.5,
				0, 2, 0, -0.25,
				0, 0, 1, 0.125,
				0, 0, 0, 1,
			},
			normal = matrix[3, 3]f32{
				1, 0.25, 0,
				-0.5, 2, 0.125,
				0, 0.75, 3,
			},
			uv = matrix[2, 2]f32{
				2, -1,
				0.5, 4,
			},
			tint = {0.2, 0.4, 0.6, 0.8},
		},
		{
			model = matrix[4, 4]f32{
				0.5, -0.5, 0, 1.0,
				0.5, 0.5, 0, 2.0,
				0, 0, 1.5, -0.5,
				0, 0, 0, 1,
			},
			normal = matrix[3, 3]f32{
				2, 0, -0.25,
				0, 1.5, 0.5,
				0.25, 0, 0.5,
			},
			uv = matrix[2, 2]f32{
				1.5, 0.25,
				-0.75, 2.5,
			},
			tint = {0.9, 0.1, 0.3, 1.0},
		},
	}
	extra := VtxExtra{
		shadow = {
			0 = matrix[4, 4]f32{1, 0, 0, 1,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1},
			1 = matrix[4, 4]f32{2, 0, 0, 0,  0, 1, 0, 1,  0, 0, 1, 0,  0, 0, 0, 1},
			2 = matrix[4, 4]f32{1, 0, 0, 0,  0, 3, 0, 0,  0, 0, 1, 2,  0, 0, 0, 1},
			3 = matrix[4, 4]f32{0.5, 0, 0, 0,  0, 0.5, 0, 0,  0, 0, 2, 0,  0, 0, 0, 1},
		},
		m = {
			0 = matrix[3, 3]f32{1, 0.5, 0,  0, 2, 0.25,  -0.5, 0, 1},
			1 = matrix[3, 3]f32{2, 0, 0.5,  0.25, 1, 0,  0, -0.5, 1.5},
		},
	}
	vp := VertPush{
		inst  = 0x1000_0000,
		extra = 0x2000_0000,
		pm = {
			0 = matrix[3, 3]f32{1, 0, 0.5,  0.25, 1, 0,  0, -0.25, 2},
			1 = matrix[3, 3]f32{0.5, 0, 0,  0, 2, 0.5,  1, 0, 1},
		},
		pm2 = {
			0 = matrix[2, 2]f32{1, 0.5,  -0.5, 2},
			1 = matrix[2, 2]f32{2, -0.25,  0.25, 0.5},
		},
		idx = 1,
	}
	spans := []Gpu_Span{
		{base = vp.inst, bytes = slice.bytes_from_ptr(&insts[0], size_of(insts))},
		{base = vp.extra, bytes = slice.bytes_from_ptr(&extra, size_of(extra))},
	}
	push_bytes := slice.bytes_from_ptr(&vp, size_of(vp))
	scratch: Scratch
	defer scratch_destroy(&scratch)

	for inst_id in 0 ..< 2 {
		NV :: 4
		pos_j, pos_i: [NV][4]f32
		var_j := make([]f32, NV * mv.varying_floats, context.temp_allocator)
		var_i := make([]f32, NV * mv.varying_floats, context.temp_allocator)
		opts := Run_Options{spans = spans, instance = inst_id}
		run_vertex(&mv.program, push_bytes, nil, NV, pos_j[:], var_j, &scratch, opts)
		sb, si := mv.program.jit_body, mv.program.jit_init
		mv.program.jit_body, mv.program.jit_init = nil, nil
		run_vertex(&mv.program, push_bytes, nil, NV, pos_i[:], var_i, &scratch, opts)
		mv.program.jit_body, mv.program.jit_init = sb, si

		ins := insts[inst_id]
		mi := (int(vp.idx) + inst_id) & 1
		for vid in 0 ..< NV {
			si_idx := (int(vp.idx) + vid) & 3
			p4 := [4]f32{f32(vid) + 0.5, f32(inst_id) - 0.25, 0.75, 1.0}
			want_pos := extra.shadow[si_idx] * (ins.model * p4)
			want_n := (ins.normal * extra.m[mi] * vp.pm[mi]) * [3]f32{1, 2, -1}
			want_uvc := vp.pm2[mi] * (ins.uv * [2]f32{0.5, 0.25})
			want_v0 := [4]f32{want_n.x, want_n.y, want_n.z, want_uvc.x}
			want_v1 := [4]f32{want_uvc.y, ins.tint.r, ins.tint.g, ins.tint.b + ins.tint.a}

			testing.expect_value(t, transmute([4]u32)pos_j[vid], transmute([4]u32)pos_i[vid])
			for c in 0 ..< 4 {
				testing.expectf(t, math.abs(pos_j[vid][c] - want_pos[c]) < 1e-5, "inst=%d v=%d pos[%d]=%v want=%v", inst_id, vid, c, pos_j[vid][c], want_pos[c])
			}
			for k in 0 ..< 8 {
				testing.expect_value(t, transmute(u32)var_j[vid * 8 + k], transmute(u32)var_i[vid * 8 + k])
			}
			got_v0 := [4]f32{var_j[vid * 8 + 0], var_j[vid * 8 + 1], var_j[vid * 8 + 2], var_j[vid * 8 + 3]}
			got_v1 := [4]f32{var_j[vid * 8 + 4], var_j[vid * 8 + 5], var_j[vid * 8 + 6], var_j[vid * 8 + 7]}
			for c in 0 ..< 4 {
				testing.expectf(t, math.abs(got_v0[c] - want_v0[c]) < 1e-4, "inst=%d v=%d v0[%d]=%v want=%v", inst_id, vid, c, got_v0[c], want_v0[c])
				testing.expectf(t, math.abs(got_v1[c] - want_v1[c]) < 1e-4, "inst=%d v=%d v1[%d]=%v want=%v", inst_id, vid, c, got_v1[c], want_v1[c])
			}
		}
	}

	// 2. Compute shader writing matrices through RW pointers (`mat4*` and `MatWrite*` with `mat4 shadow[4]`, `mat3 m[2]`, column writes).
	MatWrite :: struct {
		tag:    u32,
		shadow: [4]matrix[4, 4]f32,
		m:      [2]matrix[3, 3]f32,
	}
	CompWritePush :: struct {
		direct: u64,
		items:  u64,
		k:      i32,
	}
	csrc := `#version 310 es
layout(local_size_x = 2) in;
struct MatWrite {
	uint tag;
	mat4 shadow[4];
	mat3 m[2];
};
push CompWritePush {
	mat4*     direct;
	MatWrite* items;
	int       k;
} p;
void main() {
	uint i = gl_GlobalInvocationID.x;
	float f = float(i + 1u);
	p.direct[i] = mat4(
		vec4(f, 1.0, 2.0, 3.0),
		vec4(4.0, f + 1.0, 5.0, 6.0),
		vec4(7.0, 8.0, f + 2.0, 9.0),
		vec4(10.0, 11.0, 12.0, f + 3.0)
	);
	p.direct[i][int(i) & 3] += vec4(100.0);
	p.items[i].tag = i + 10u;
	int ks = (p.k + int(i)) & 3;
	int km = (p.k + int(i)) & 1;
	p.items[i].shadow[ks] = mat4(f);
	p.items[i].shadow[ks][km] = vec4(50.0, 60.0, 70.0, 80.0);
	p.items[i].m[km] = mat3(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0), vec3(7.0, 8.0, f + 9.0));
}`
	mc, cerrs, cok := compile(csrc, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "part_a comp write compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		expect_spirv_v13(t, "part_a_comp_write", mc.spirv)
		expect_jit(t, &mc.program, "part_a_comp_write")
		cp := CompWritePush{direct = 0x3000_0000, items = 0x4000_0000, k = 1}
		Ctx :: struct {
			d_out:   [2]matrix[4, 4]f32,
			i_out:   [2]MatWrite,
			d_jit:   [2]matrix[4, 4]f32,
			i_jit:   [2]MatWrite,
			has_jit: bool,
		}
		ctx: Ctx
		run_compute_both_engines(t, &mc.program, slice.bytes_from_ptr(&cp, size_of(cp)), {1, 1, 1},
			{spans = {
				{base = cp.direct, bytes = slice.bytes_from_ptr(&ctx.d_out[0], size_of(ctx.d_out))},
				{base = cp.items, bytes = slice.bytes_from_ptr(&ctx.i_out[0], size_of(ctx.i_out))},
			}},
			"part_a_comp_write",
			proc(u: rawptr) {
				c := (^Ctx)(u)
				c.d_out = {}
				c.i_out = {}
			},
			proc(t: ^testing.T, eng: string, u: rawptr) {
				c := (^Ctx)(u)
				testing.expect_value(t, c.i_out[0].tag, u32(10))
				testing.expect_value(t, c.i_out[1].tag, u32(11))
				// i = 0 -> ks = 1, km = 1 -> column 1 in Odin is [row, 1]
				testing.expect_value(t, c.i_out[0].shadow[1][0, 1], f32(50))
				testing.expect_value(t, c.i_out[0].shadow[1][3, 1], f32(80))
				testing.expect_value(t, c.i_out[0].shadow[1][0, 0], f32(1))
				testing.expect_value(t, c.i_out[0].m[1][2, 2], f32(10))
				testing.expect_value(t, c.d_out[0][0, 0], f32(101))
				testing.expect_value(t, c.d_out[1][1, 1], f32(103))
				if eng == "jit" {
					c.d_jit = c.d_out
					c.i_jit = c.i_out
					c.has_jit = true
				} else if c.has_jit {
					testing.expect(t, slice.equal(slice.bytes_from_ptr(&c.d_out[0], size_of(c.d_out)), slice.bytes_from_ptr(&c.d_jit[0], size_of(c.d_jit))), "direct matrix write jit vs interp mismatch")
					testing.expect(t, slice.equal(slice.bytes_from_ptr(&c.i_out[0], size_of(c.i_out)), slice.bytes_from_ptr(&c.i_jit[0], size_of(c.i_jit))), "MatWrite struct matrix write jit vs interp mismatch")
				}
			}, &ctx)
	}
}

@(test)
test_jit_buffer_table_high_bindings :: proc(t: ^testing.T) {
	// 8 push pointers: test bindings 4, 5, 6, 7 across uniform, divergent,
	// straddling-end, past-end, and missing/unresolved spans.
	fsrc := `#version 300 es
precision highp float;
push EightPtrs {
	readonly vec4* p0;
	readonly vec4* p1;
	readonly vec4* p2;
	readonly vec4* p3;
	readonly vec4* p4;
	readonly vec4* p5;
	readonly vec4* p6;
	readonly vec4* p7;
} u;
out vec4 color;
void main() {
	int lx = int(gl_FragCoord.x);
	vec4 a = u.p4[1];
	vec4 b = u.p5[lx & 3];
	vec4 c = u.p6[lx & 1] + u.p6[10];
	vec4 d = u.p7[0];
	color = a + b + c + d;
}`
	mf, ferrs, fok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "8-ptr frag compile: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(mf)
	if fok {
		expect_spirv_v13(t, "jit_buf_8ptrs", mf.spirv)
		expect_jit(t, &mf.program, "jit_buf_8ptrs")

		EightPush :: struct { p0, p1, p2, p3, p4, p5, p6, p7: u64 }
		b4 := [2][4]f32{{9, 9, 9, 9}, {1, 2, 3, 4}}
		b5 := [4][4]f32{{0.5, 0, 0, 0}, {0, 0.5, 0, 0}, {0, 0, 0.5, 0}, {0, 0, 0, 0.5}}
		// 7 floats: element 0 is in bounds; element 1 straddles (has 3 valid floats, 4th OOB -> 0).
		b6 := [7]f32{10, 20, 30, 40, 100, 200, 300}
		pb := EightPush{p4 = 0x4000_0000, p5 = 0x5000_0000, p6 = 0x6000_0000, p7 = 0}
		spans := []Gpu_Span{
			{base = pb.p4, bytes = slice.bytes_from_ptr(&b4, size_of(b4))},
			{base = pb.p5, bytes = slice.bytes_from_ptr(&b5, size_of(b5))},
			{base = pb.p6, bytes = slice.bytes_from_ptr(&b6, size_of(b6))},
		}
		scratch: Scratch
		defer scratch_destroy(&scratch)
		out_j, out_i: [8][4]f32
		run_f32(&mf.program, slice.bytes_from_ptr(&pb, size_of(pb)), 8, 1, out_j[:], &scratch, {spans = spans})
		sb, si := mf.program.jit_body, mf.program.jit_init
		mf.program.jit_body, mf.program.jit_init = nil, nil
		run_f32(&mf.program, slice.bytes_from_ptr(&pb, size_of(pb)), 8, 1, out_i[:], &scratch, {spans = spans})
		mf.program.jit_body, mf.program.jit_init = sb, si

		for x in 0 ..< 8 {
			testing.expect_value(t, transmute([4]u32)out_j[x], transmute([4]u32)out_i[x])
		}
		// Lane 0 (lx=0 -> b6[0]={10,20,30,40}), Lane 1 (lx=1 -> b6[1]={100,200,300,0}):
		testing.expect_value(t, out_j[0], [4]f32{11.5, 22, 33, 44})
		testing.expect_value(t, out_j[1], [4]f32{101, 202.5, 303, 4})
	}

	// Compute Store_Buf and atomicAdd at binding 5 (6 pointers).
	csrc := `#version 310 es
layout(local_size_x = 4, local_size_y = 1) in;
push SixCompute {
	readonly uint* b0;
	readonly uint* b1;
	readonly uint* b2;
	readonly uint* b3;
	uint* dst;
	uint* hist;
} c;
void main() {
	uint x = gl_GlobalInvocationID.x;
	c.dst[x] = x * 10u + 7u;
	uint prev = atomicAdd(c.hist[x & 1u], x + 1u);
	c.dst[x + 4u] = prev;
}`
	mc, cerrs, cok := compile(csrc, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "6-ptr compute compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		expect_spirv_v13(t, "jit_buf_comp5", mc.spirv)
		expect_jit(t, &mc.program, "jit_buf_comp5")

		SixCompPush :: struct { b0, b1, b2, b3, dst, hist: u64 }
		dst_j, dst_i: [8]u32
		hist_j := [2]u32{100, 200}
		hist_i := [2]u32{100, 200}
		pb := SixCompPush{dst = 0x5000_0000, hist = 0x6000_0000}
		pb_bytes := slice.bytes_from_ptr(&pb, size_of(pb))
		scratch: Scratch
		defer scratch_destroy(&scratch)

		run_compute(&mc.program, pb_bytes, {1, 1, 1}, &scratch, {spans = {
			{base = pb.dst, bytes = slice.bytes_from_ptr(&dst_j, size_of(dst_j))},
			{base = pb.hist, bytes = slice.bytes_from_ptr(&hist_j, size_of(hist_j))},
		}})
		sb, si := mc.program.jit_body, mc.program.jit_init
		mc.program.jit_body, mc.program.jit_init = nil, nil
		run_compute(&mc.program, pb_bytes, {1, 1, 1}, &scratch, {spans = {
			{base = pb.dst, bytes = slice.bytes_from_ptr(&dst_i, size_of(dst_i))},
			{base = pb.hist, bytes = slice.bytes_from_ptr(&hist_i, size_of(hist_i))},
		}})
		mc.program.jit_body, mc.program.jit_init = sb, si

		testing.expect_value(t, dst_j, dst_i)
		testing.expect_value(t, hist_j, hist_i)
		testing.expect_value(t, hist_j, [2]u32{104, 206})
		testing.expect_value(t, dst_j[0], u32(7))
		testing.expect_value(t, dst_j[3], u32(37))
	}

	// Highest binding k = 255 (256 SDL_GPU storage buffers) checks against u8 overflow,
	// and 257 storage buffers is diagnosed cleanly.
	build_many_buf_shader :: proc(count: int, allocator := context.temp_allocator) -> string {
		sb := strings.builder_make(allocator)
		strings.write_string(&sb, "#version 300 es\nprecision highp float;\n")
		for i in 0 ..< count {
			fmt.sbprintf(&sb, "layout(std430) readonly buffer B%d {{ vec4 data[]; }} b%d;\n", i, i)
		}
		fmt.sbprintf(&sb, "out vec4 c;\nvoid main() {{ c = b%d.data[0] + b%d.data[int(gl_FragCoord.x) & 1]; }}\n", count - 1, count - 1)
		return strings.to_string(sb)
	}
	src256 := build_many_buf_shader(256)
	m256, e256, ok256 := compile(src256, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu, no_spirv = true, no_msl = true})
	testing.expectf(t, ok256, "256-buf compile: %s", format_errors(e256, context.temp_allocator))
	defer destroy(m256)
	if ok256 {
		expect_jit(t, &m256.program, "jit_buf_256")
		bufs := make([][]u32, 256, context.temp_allocator)
		last := [2][4]f32{{1, 2, 3, 4}, {10, 20, 30, 40}}
		bufs[255] = slice.reinterpret([]u32, slice.bytes_from_ptr(&last, size_of(last)))
		scratch: Scratch
		defer scratch_destroy(&scratch)
		oj, oi: [2][4]f32
		run_f32(&m256.program, nil, 2, 1, oj[:], &scratch, {buffers = bufs})
		sb, si := m256.program.jit_body, m256.program.jit_init
		m256.program.jit_body, m256.program.jit_init = nil, nil
		run_f32(&m256.program, nil, 2, 1, oi[:], &scratch, {buffers = bufs})
		m256.program.jit_body, m256.program.jit_init = sb, si
		testing.expect_value(t, transmute([4]u32)oj[0], transmute([4]u32)oi[0])
		testing.expect_value(t, transmute([4]u32)oj[1], transmute([4]u32)oi[1])
		testing.expect_value(t, oj[0], [4]f32{2, 4, 6, 8})
		testing.expect_value(t, oj[1], [4]f32{11, 22, 33, 44})
	}
	src257 := build_many_buf_shader(257)
	m257, e257, ok257 := compile(src257, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu, no_spirv = true, no_msl = true, no_cpu = true})
	defer destroy(m257)
	testing.expect(t, !ok257, "257 buffers should be diagnosed")
	if !ok257 && len(e257) > 0 {
		testing.expect_value(t, e257[0].code, Error_Code.Too_Many_Channels)
	}
}

@(test)
test_oplat_part_a_pointee_handles :: proc(t: ^testing.T) {
	// 1. Layout oracle against Odin structs (including handle arrays and texture2DArray).
	Odin_Mat :: struct {
		albedo: u32,
		smp:    u32,
		tint:   [4]f32,
	}
	Odin_Draw :: struct {
		pad: f32,
		tex: [4]u32,
		smp: u32,
	}
	Odin_ArrMat :: struct {
		arr:  u32,
		smp:  u32,
		tint: [4]f32,
	}
	#assert(size_of(Odin_Mat) == 24)
	#assert(align_of(Odin_Mat) == 4)
	#assert(size_of(Odin_Draw) == 24)
	#assert(align_of(Odin_Draw) == 4)
	#assert(size_of(Odin_ArrMat) == 24)

	src_layout := `#version 300 es
precision highp float;
struct Mat { texture2D albedo; sampler smp; vec4 tint; };
struct Draw { float pad; texture2D tex[4]; sampler smp; };
struct ArrMat { texture2DArray arr; sampler smp; vec4 tint; };
push P {
	readonly Mat* mat;
	readonly Draw* draw;
	readonly ArrMat* amat;
	sampler push_smp;
} d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 c;
void main() {
	vec4 a = texture(d.mat[0].albedo, d.push_smp, uv) * d.mat[0].tint;
	vec4 b = texture(d.draw[0].tex[3], d.draw[0].smp, uv);
	vec4 d2 = texture(d.amat[0].arr, d.amat[0].smp, vec3(uv, 1.0)) * d.amat[0].tint;
	c = a + b + d2;
}`
	ml, lerrs, lok := compile(src_layout, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, lok, "pointee handle layout compile: %s", format_errors(lerrs, context.temp_allocator))
	defer destroy(ml)
	if lok {
		expect_spirv_v13(t, "pointee_handle_layout", ml.spirv)
		sm_mat, mok := find_struct(ml, "Mat")
		testing.expect(t, mok && sm_mat.size == size_of(Odin_Mat) && sm_mat.align == align_of(Odin_Mat))
		if mok && len(sm_mat.fields) == 3 {
			testing.expect_value(t, sm_mat.fields[0].offset, int(offset_of(Odin_Mat, albedo)))
			testing.expect_value(t, sm_mat.fields[1].offset, int(offset_of(Odin_Mat, smp)))
			testing.expect_value(t, sm_mat.fields[2].offset, int(offset_of(Odin_Mat, tint)))
		}
		sm_draw, dok := find_struct(ml, "Draw")
		testing.expect(t, dok && sm_draw.size == size_of(Odin_Draw) && sm_draw.align == align_of(Odin_Draw))
		if dok && len(sm_draw.fields) == 3 {
			testing.expect_value(t, sm_draw.fields[0].offset, int(offset_of(Odin_Draw, pad)))
			testing.expect_value(t, sm_draw.fields[1].offset, int(offset_of(Odin_Draw, tex)))
			testing.expect_value(t, sm_draw.fields[2].offset, int(offset_of(Odin_Draw, smp)))
		}
		sm_arr, aok := find_struct(ml, "ArrMat")
		testing.expect(t, aok && sm_arr.size == size_of(Odin_ArrMat) && sm_arr.align == align_of(Odin_ArrMat))
		for sub in ([?]string{
			"uint ok_tex[4];",
			"static_assert(sizeof(oksl_push_Draw) == 24, \"\");",
			"static_assert(alignof(oksl_push_Draw) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Draw, ok_pad) == 0, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Draw, ok_tex) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Draw, ok_smp) == 20, \"\");",
			"uint ok_arr;",
			"static_assert(sizeof(oksl_push_ArrMat) == 24, \"\");",
			"static_assert(alignof(oksl_push_ArrMat) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrMat, ok_arr) == 0, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrMat, ok_smp) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrMat, ok_tint) == 8, \"\");",
			"tables.tex2d_array[(u.ok_amat[0u].ok_arr) & 0xFFFFu].t",
		}) {
			testing.expectf(t, strings.contains(ml.msl, sub), "pointee handle layout msl missing %q:\n%s", sub, ml.msl)
		}
		for bad in ([?]string{"packed_uint2", "uint2("}) {
			testing.expectf(t, !strings.contains(ml.msl, bad), "pointee handle layout msl unexpected %q", bad)
		}
	}

	// Handle arrays and texture2DArray in pointee structs matching o3d Material_Block / Frame_Block shapes.
	src_handle_arrays := `#version 300 es
precision highp float;
struct Mat { vec4 tint; texture2D maps[4]; sampler smp; };
struct ArrBlock { vec4 size; texture2DArray layers[4]; sampler smps[2]; };
struct Frame { vec4 size; texture2DArray layers; texture2D depth; sampler smp; };
push P {
	readonly Mat* mat;
	readonly ArrBlock* arr;
	readonly Frame* frame;
} d;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 c;
void main() {
	vec4 a = texture(d.mat[0].maps[2], d.mat[0].smp, uv) * d.mat[0].tint;
	vec4 b = texture(d.arr[0].layers[3], d.arr[0].smps[1], vec3(uv, 1.0)) * d.arr[0].size;
	vec4 f = textureLod(d.frame[0].layers, d.frame[0].smp, vec3(uv, 1.0), 0.0) + textureLod(d.frame[0].depth, d.frame[0].smp, uv, 0.0) * d.frame[0].size;
	c = a + b + f;
}`
	mha, haerrs, haok := compile(src_handle_arrays, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, haok, "pointee handle arrays compile: %s", format_errors(haerrs, context.temp_allocator))
	defer destroy(mha)
	if haok {
		expect_spirv_v13(t, "pointee_handle_arrays", mha.spirv)
		for sub in ([?]string{
			"uint ok_maps[4];",
			"static_assert(sizeof(oksl_push_Mat) == 36, \"\");",
			"static_assert(alignof(oksl_push_Mat) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Mat, ok_tint) == 0, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Mat, ok_maps) == 16, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Mat, ok_smp) == 32, \"\");",
			"uint ok_layers[4];",
			"uint ok_smps[2];",
			"static_assert(sizeof(oksl_push_ArrBlock) == 40, \"\");",
			"static_assert(alignof(oksl_push_ArrBlock) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrBlock, ok_size) == 0, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrBlock, ok_layers) == 16, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_ArrBlock, ok_smps) == 32, \"\");",
			"uint ok_layers;",
			"uint ok_depth;",
			"static_assert(sizeof(oksl_push_Frame) == 28, \"\");",
			"static_assert(alignof(oksl_push_Frame) == 4, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Frame, ok_size) == 0, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Frame, ok_layers) == 16, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Frame, ok_depth) == 20, \"\");",
			"static_assert(__builtin_offsetof(oksl_push_Frame, ok_smp) == 24, \"\");",
			"tables.tex2d[(u.ok_mat[0u].ok_maps[2u]) & 0xFFFFu].t",
			"tables.tex2d_array[(u.ok_arr[0u].ok_layers[3u]) & 0xFFFFu].t",
			"oksl_smp[(u.ok_arr[0u].ok_smps[1u]) & 0xFFFFu].s",
			"tables.tex2d_array[(u.ok_frame[0u].ok_layers) & 0xFFFFu].t",
		}) {
			testing.expectf(t, strings.contains(mha.msl, sub), "pointee handle arrays msl missing %q:\n%s", sub, mha.msl)
		}
		for bad in ([?]string{"packed_uint2", "uint2("}) {
			testing.expectf(t, !strings.contains(mha.msl, bad), "pointee handle arrays msl unexpected %q", bad)
		}
	}

	// Validate testdata/oplat/pointee_handles.{vert,frag} pipeline too.
	vs_ph := #load("testdata/oplat/pointee_handles.vert", string)
	fs_ph := #load("testdata/oplat/pointee_handles.frag", string)
	pipe_ph, ph_errs, ph_ok := compile_pipeline({vertex = vs_ph, fragment = fs_ph}, {layout = .Oplat})
	testing.expectf(t, ph_ok, "pointee_handles pipeline: %s", format_errors(ph_errs, context.temp_allocator))
	defer destroy_pipeline(pipe_ph)
	if ph_ok {
		expect_spirv_v13(t, "pointee_handles_vert", pipe_ph.vertex.spirv)
		expect_spirv_v13(t, "pointee_handles_frag", pipe_ph.fragment.spirv)
	}

	// 2. Every required diagnostic.
	Bad :: struct {
		name:  string,
		src:   string,
		stage: Stage,
		code:  Error_Code,
	}
	bads := [?]Bad{
		{
			"dynamic_ptr_element_tex",
			`#version 300 es
			precision highp float;
			struct Mat { texture2D albedo; sampler smp; };
			push P { readonly Mat* mats; int idx; } d;
			layout(location = 0) in vec2 uv;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.mats[d.idx].albedo, d.mats[0].smp, uv); }`,
			.Fragment, .Handle_Dynamic_Index,
		},
		{
			"dynamic_array_member_tex",
			`#version 300 es
			precision highp float;
			struct Draw { texture2D tex[4]; sampler smp; };
			push P { readonly Draw* draw; int idx; } d;
			layout(location = 0) in vec2 uv;
			layout(location = 0) out vec4 c;
			void main() { c = texture(d.draw[0].tex[d.idx], d.draw[0].smp, uv); }`,
			.Fragment, .Handle_Dynamic_Index,
		},
		{
			"dynamic_handle_helper_arg",
			`#version 300 es
			precision highp float;
			struct Mat { texture2D albedo; sampler smp; };
			push P { readonly Mat* mats; sampler s; int idx; } d;
			vec4 h(texture2D t, sampler s, vec2 uv) { return texture(t, s, uv); }
			layout(location = 0) in vec2 uv;
			layout(location = 0) out vec4 c;
			void main() { c = h(d.mats[d.idx].albedo, d.s, uv); }`,
			.Fragment, .Handle_Dynamic_Index,
		},
		{
			"whole_handle_struct_copy_local",
			`#version 300 es
			precision highp float;
			struct Mat { texture2D albedo; sampler smp; vec4 tint; };
			push P { readonly Mat* mat; } d;
			layout(location = 0) out vec4 c;
			void main() { Mat m = d.mat[0]; c = m.tint; }`,
			.Fragment, .Handle_Struct_Copy,
		},
		{
			"handle_struct_param",
			`#version 300 es
			precision highp float;
			struct Mat { texture2D albedo; };
			float f(Mat m) { return 1.0; }
			layout(location = 0) out vec4 c;
			void main() { c = vec4(1.0); }`,
			.Fragment, .Handle_Struct_Copy,
		},
		{
			"write_handle_field_compute",
			`#version 310 es
			layout(local_size_x = 1) in;
			struct Mat { texture2D albedo; float x; };
			push P { Mat* mat; } c;
			void main() { c.mat[0].albedo = c.mat[1].albedo; }`,
			.Compute, .Read_Only,
		},
		{
			"write_handle_struct_compute",
			`#version 310 es
			layout(local_size_x = 1) in;
			struct Mat { texture2D albedo; float x; };
			push P { Mat* mat; } c;
			void main() { c.mat[0] = c.mat[1]; }`,
			.Compute, .Read_Only,
		},
	}
	for b in bads {
		bm, berrs, bok := compile(b.src, {profile = .Glsl, stage = b.stage, layout = .Oplat, no_spirv = true, no_msl = true, no_cpu = true})
		defer destroy(bm)
		testing.expectf(t, !bok, "%s: expected compile failure", b.name)
		if !bok && len(berrs) > 0 {
			has_code := false
			for er in berrs {
				if er.code == b.code {
					has_code = true
					break
				}
			}
			testing.expectf(t, has_code, "%s: expected %v, got %s", b.name, b.code, format_errors(berrs, context.temp_allocator))
		}
	}

	// 3. CPU parity (JIT asserted present == interpreter) against push-handle reference:
	//    - pointee tex + push smp,
	//    - both pointee,
	//    - nested draw[0].tex[3],
	//    - texture2DArray in pointee struct + reading non-handle struct field,
	//    - helper taking handles,
	//    - upper 16-bit generation tags,
	//    - unresolved pointer & out-of-range offset -> zero texture.
	ref_src := `#version 300 es
precision highp float;
push Ref {
	texture2D t0;
	sampler   s0;
	texture2D t1;
	sampler   s1;
	texture2D t3;
	texture2DArray arr;
	sampler   sa;
	vec4      tint;
} r;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 c;
vec4 samp_helper(texture2D t, sampler s, vec2 uv) {
	return textureLod(t, s, uv, 0.0);
}
void main() {
	vec4 a = texture(r.t0, r.s0, v_uv);
	vec4 b = samp_helper(r.t1, r.s1, v_uv * 0.5);
	vec4 c3 = texture(r.t3, r.s0, v_uv + vec2(0.125, 0.25));
	vec4 d2 = texture(r.arr, r.sa, vec3(v_uv, 1.0)) * r.tint;
	c = 0.25 * (a + b + c3 + d2);
}`
	pt_src := `#version 300 es
precision highp float;
struct Mat { texture2D albedo; sampler smp; vec4 tint; };
struct Draw { float pad; texture2D tex[4]; sampler smp; };
struct ArrMat { texture2DArray arr; sampler smp; vec4 tint; };
push Pt {
	sampler push_smp;
	readonly Mat* mat;
	readonly Draw* draw;
	readonly ArrMat* amat;
} d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 c;
vec4 samp_helper(texture2D t, sampler s, vec2 uv) {
	return textureLod(t, s, uv, 0.0);
}
void main() {
	vec4 a = texture(d.mat[0].albedo, d.push_smp, v_uv);
	vec4 b = samp_helper(d.mat[1].albedo, d.mat[1].smp, v_uv * 0.5);
	vec4 c3 = texture(d.draw[0].tex[3], d.push_smp, v_uv + vec2(0.125, 0.25));
	vec4 d2 = texture(d.amat[0].arr, d.amat[0].smp, vec3(v_uv, 1.0)) * d.amat[0].tint;
	c = 0.25 * (a + b + c3 + d2);
}`
	mref, rerrs, rok := compile(ref_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, rok, "push ref compile: %s", format_errors(rerrs, context.temp_allocator))
	defer destroy(mref)
	mpt, perrs, pok := compile(pt_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, pok, "pointee handles compile: %s", format_errors(perrs, context.temp_allocator))
	defer destroy(mpt)
	if !(rok && pok) {
		return
	}
	expect_spirv_v13(t, "pt_handles_ref", mref.spirv)
	expect_spirv_v13(t, "pt_handles_pt", mpt.spirv)
	expect_jit(t, &mpt.program, "pt_handles_pt")

	px0 := [4][4]f32{{0.2, 0.4, 0.6, 1.0}, {0.8, 0.1, 0.3, 1.0}, {0.5, 0.9, 0.2, 1.0}, {0.1, 0.7, 0.9, 1.0}}
	px1 := [4][4]f32{{0.9, 0.2, 0.4, 1.0}, {0.3, 0.8, 0.7, 1.0}, {0.4, 0.3, 0.9, 1.0}, {0.7, 0.6, 0.2, 1.0}}
	pxa := [8][4]f32{
		{0.1, 0.1, 0.1, 1}, {0.2, 0.2, 0.2, 1}, {0.3, 0.3, 0.3, 1}, {0.4, 0.4, 0.4, 1},
		{0.9, 0.5, 0.2, 1}, {0.3, 0.8, 0.4, 1}, {0.6, 0.2, 0.7, 1}, {0.8, 0.9, 0.1, 1},
	}
	textures := [4]Channel_Image{
		{}, // slot 0 = empty / zero
		channel_image(px0[:], 2, 2, .Linear),
		channel_image(px1[:], 2, 2, .Nearest),
		{data = ([^]f32)(&pxa[0])[:len(pxa) * 4], width = 2, height = 2, components = 4, layers = 2},
	}

	RefPush :: struct { t0, s0, t1, s1, t3, arr, sa: u32, tint: [4]f32 }
	PtPush :: struct { push_smp, _pad: u32, mat, draw, amat: u64 }
	tint := [4]f32{0.75, 0.5, 0.8, 1.0}
	rp := RefPush{t0 = 1, s0 = 0, t1 = 2, s1 = 1, t3 = 1, arr = 3, sa = 0, tint = tint}
	mats := [2]Odin_Mat{
		{albedo = 0x0013_0000 | 1, smp = 0x0021_0000 | 0, tint = tint},
		{albedo = 0x0045_0000 | 2, smp = 0x0067_0000 | 1, tint = tint},
	}
	draw := Odin_Draw{tex = {0, 0, 0, 0x0089_0000 | 1}, smp = 0}
	amat := Odin_ArrMat{arr = 0x00AB_0000 | 3, smp = 0x00CD_0000 | 0, tint = tint}
	pp := PtPush{push_smp = 0, mat = 0x1000_0000, draw = 0x2000_0000, amat = 0x3000_0000}
	spans := []Gpu_Span{
		{base = pp.mat, bytes = slice.bytes_from_ptr(&mats[0], size_of(mats))},
		{base = pp.draw, bytes = slice.bytes_from_ptr(&draw, size_of(draw))},
		{base = pp.amat, bytes = slice.bytes_from_ptr(&amat, size_of(amat))},
	}

	W, H :: 4, 4
	scratch: Scratch
	defer scratch_destroy(&scratch)
	ref_out, pt_jit, pt_int: [W * H][4]f32
	run_f32(&mref.program, slice.bytes_from_ptr(&rp, size_of(rp)), W, H, ref_out[:], &scratch, {textures = textures[:], samplers = OPLAT_SAMPLERS[:]})
	run_f32(&mpt.program, slice.bytes_from_ptr(&pp, size_of(pp)), W, H, pt_jit[:], &scratch, {spans = spans, textures = textures[:], samplers = OPLAT_SAMPLERS[:]})
	sb, si := mpt.program.jit_body, mpt.program.jit_init
	mpt.program.jit_body, mpt.program.jit_init = nil, nil
	run_f32(&mpt.program, slice.bytes_from_ptr(&pp, size_of(pp)), W, H, pt_int[:], &scratch, {spans = spans, textures = textures[:], samplers = OPLAT_SAMPLERS[:]})
	mpt.program.jit_body, mpt.program.jit_init = sb, si

	for i in 0 ..< W * H {
		testing.expect_value(t, transmute([4]u32)pt_jit[i], transmute([4]u32)ref_out[i])
		testing.expect_value(t, transmute([4]u32)pt_jit[i], transmute([4]u32)pt_int[i])
	}

	// Unresolved pointer & out-of-range offset -> reads slot 0 (zero texture).
	oob_src := `#version 300 es
precision highp float;
struct Mat { texture2D albedo; sampler smp; vec4 tint; };
push Pt { readonly Mat* mat; readonly Mat* short_mat; } d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 c;
void main() {
	vec4 a = texture(d.mat[0].albedo, d.mat[0].smp, v_uv);
	vec4 b = texture(d.short_mat[1].albedo, d.short_mat[1].smp, v_uv);
	c = a + b;
}`
	moob, oerrs, ook := compile(oob_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ook, "oob pointee handle compile: %s", format_errors(oerrs, context.temp_allocator))
	defer destroy(moob)
	if ook {
		expect_spirv_v13(t, "pt_handles_oob", moob.spirv)
		expect_jit(t, &moob.program, "pt_handles_oob")
		OobPush :: struct { mat, short_mat: u64 }
		one_mat := Odin_Mat{albedo = 1, smp = 0}
		// Unresolved mat=0, short_mat covers only 1 Mat while shader indexes short_mat[1].
		op := OobPush{mat = 0, short_mat = 0x1000_0000}
		out_o: [4][4]f32
		run_f32(&moob.program, slice.bytes_from_ptr(&op, size_of(op)), 2, 2, out_o[:], &scratch, {
			spans    = {{base = op.short_mat, bytes = slice.bytes_from_ptr(&one_mat, size_of(one_mat))}},
			textures = textures[:],
			samplers = OPLAT_SAMPLERS[:],
		})
		for px in out_o {
			testing.expect_value(t, px, [4]f32{0, 0, 0, 0})
		}
	}
}

@(test)
test_jit_a64_divergent_load_buf :: proc(t: ^testing.T) {
	// Part E: divergent Load_Buf across all 8 lanes (n = 1..4), strides 1/3/5/11,
	// OOB lanes, 2^32 index wraparound, missing/empty bindings, self-aliasing,
	// and partial batches (< 8 live lanes).
	//
	// 1. Vertex pulls with divergent indices, strides 1, 3, 5, 11, and partial batches.
	S1 :: struct { a: u32 }
	S3 :: struct { a: u32, b: [2]u32 }
	S5 :: struct { a: [2]u32, b: [3]u32 }
	S11 :: struct {
		v4: [4]u32,
		v3: [3]u32,
		v2: [2]u32,
		s0: u32,
		s1: u32,
	}
	#assert(size_of(S1) == 4)
	#assert(size_of(S3) == 12)
	#assert(size_of(S5) == 20)
	#assert(size_of(S11) == 44)

	vsrc := `#version 310 es
precision highp float;
struct S1 { uint a; };
struct S3 { uint a; uvec2 b; };
struct S5 { uvec2 a; uvec3 b; };
struct S11 {
	uvec4 v4;
	uvec3 v3;
	uvec2 v2;
	uint s0;
	uint s1;
};
push DivVertPush {
	readonly S1*  b1;
	readonly S3*  b3;
	readonly S5*  b5;
	readonly uint* idx;
	readonly S11* b11;
	readonly uint* chain;
	readonly uint* missing;
} u;
layout(location = 0) out vec4 v_out0;
layout(location = 1) out vec4 v_out1;
void main() {
	uint vi = uint(gl_VertexID);
	uint k = u.idx[vi];
	// Self-aliasing chain load (Load_Buf where dst == a):
	uint c = u.chain[vi];
	c = u.chain[c];
	c = u.chain[c];
	S1 r1 = u.b1[k];
	S3 r3 = u.b3[k];
	S5 r5 = u.b5[k];
	S11 r11 = u.b11[k];
	uint m = u.missing[k];
	uvec4 mix0 = r11.v4 ^ uvec4(r11.v3, r11.s0) ^ uvec4(r5.b, r3.a) ^ uvec4(r1.a, r3.b, r5.a.x) ^ uvec4(c ^ m);
	uvec4 mix1 = uvec4(r11.v2, r11.s1, r5.a.y) + uvec4(k, r11.v3.x, r5.b.z, r3.b.y);
	gl_Position = uintBitsToFloat(mix0);
	v_out0 = uintBitsToFloat(mix0 ^ mix1);
	v_out1 = uintBitsToFloat(mix1);
}`
	mv, verrs, vok := compile(vsrc, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	testing.expectf(t, vok, "divergent vert compile: %s", format_errors(verrs, context.temp_allocator))
	defer destroy(mv)
	if vok {
		expect_spirv_v13(t, "a64_div_vert", mv.spirv)
		expect_jit(t, &mv.program, "a64_div_vert")

		// Back every slice with sentinel 0xDEAD_BEEF words right past the end.
		b1_back := [12]S1{}
		b3_back := [12]S3{}
		b5_back := [12]S5{}
		b11_back := [12]S11{}
		for &x in b1_back { x = {0xDEAD_BEEF} }
		for &x in b3_back { x = {0xDEAD_BEEF, {0xDEAD_BEEF, 0xDEAD_BEEF}} }
		for &x in b5_back { x = {{0xDEAD_BEEF, 0xDEAD_BEEF}, {0xDEAD_BEEF, 0xDEAD_BEEF, 0xDEAD_BEEF}} }
		for &x in b11_back {
			x = {
				v4 = {0xDEAD_BEEF, 0xDEAD_BEEF, 0xDEAD_BEEF, 0xDEAD_BEEF},
				v3 = {0xDEAD_BEEF, 0xDEAD_BEEF, 0xDEAD_BEEF},
				v2 = {0xDEAD_BEEF, 0xDEAD_BEEF},
				s0 = 0xDEAD_BEEF,
				s1 = 0xDEAD_BEEF,
			}
		}
		LEN :: 8
		for i in 0 ..< LEN {
			u := u32(i + 1)
			b1_back[i] = {a = 0x1000_0000 + u}
			b3_back[i] = {a = 0x2000_0000 + u, b = {0x2100_0000 + u * 3, 0x2200_0000 + u * 5}}
			b5_back[i] = {a = {0x3000_0000 + u * 7, 0x3100_0000 + u * 11}, b = {0x3200_0000 + u, 0x3300_0000 + u * 2, 0x3400_0000 + u * 3}}
			b11_back[i] = {
				v4 = {0x4000_0000 + u, 0x4100_0000 + u * 2, 0x4200_0000 + u * 3, 0x4300_0000 + u * 4},
				v3 = {0x4400_0000 + u * 5, 0x4500_0000 + u * 6, 0x4600_0000 + u * 7},
				v2 = {0x4700_0000 + u * 8, 0x4800_0000 + u * 9},
				s0 = 0x4900_0000 + u * 10,
				s1 = 0x4A00_0000 + u * 11,
			}
		}
		// 13 vertices so both full (8) and partial (5) batches execute, including
		// distinct in-bounds indices, exact OOB (8), past-OOB (99), and 2^32 wrap (0xFFFF_FFFF, 0x5555_5556).
		idx_arr := [13]u32{3, 0, 5, 8, 7, 2, 0xFFFF_FFFF, 4, 6, 1, 99, 0x5555_5556, 7}
		chain_arr := [13]u32{5, 11, 0, 7, 9, 2, 12, 3, 1, 4, 8, 6, 10}

		DivVertPush :: struct {
			b1, b3, b5, idx, b11, chain, missing: u64,
		}
		pb := DivVertPush {
			b1      = 0x1000_0000,
			b3      = 0x2000_0000,
			b5      = 0x3000_0000,
			idx     = 0x4000_0000,
			b11     = 0x5000_0000,
			chain   = 0x6000_0000,
			missing = 0, // unresolved binding
		}
		spans := [6]Gpu_Span {
			{base = pb.b1, bytes = slice.bytes_from_ptr(&b1_back[0], LEN * size_of(S1))},
			{base = pb.b3, bytes = slice.bytes_from_ptr(&b3_back[0], LEN * size_of(S3))},
			{base = pb.b5, bytes = slice.bytes_from_ptr(&b5_back[0], LEN * size_of(S5))},
			{base = pb.idx, bytes = slice.bytes_from_ptr(&idx_arr[0], len(idx_arr) * size_of(u32))},
			{base = pb.b11, bytes = slice.bytes_from_ptr(&b11_back[0], LEN * size_of(S11))},
			{base = pb.chain, bytes = slice.bytes_from_ptr(&chain_arr[0], len(chain_arr) * size_of(u32))},
		}
		uniforms := slice.bytes_from_ptr(&pb, size_of(DivVertPush))

		scratch: Scratch
		defer scratch_destroy(&scratch)

		pos_j, pos_i: [13][4]f32
		var_j, var_i: [13 * 8]f32

		// All-8-lanes divergent and in-bounds (exercises the fast gather paths for n=1..4, strides 1/3/5/11):
		idx_inb := [8]u32{3, 0, 5, 1, 7, 2, 6, 4}
		spans_inb := spans
		spans_inb[3] = {base = pb.idx, bytes = slice.bytes_from_ptr(&idx_inb[0], len(idx_inb) * size_of(u32))}
		run_vertex(&mv.program, uniforms, nil, 8, pos_j[:8], var_j[:8 * 8], &scratch, {spans = spans_inb[:]})
		sb, si := mv.program.jit_body, mv.program.jit_init
		mv.program.jit_body, mv.program.jit_init = nil, nil
		run_vertex(&mv.program, uniforms, nil, 8, pos_i[:8], var_i[:8 * 8], &scratch, {spans = spans_inb[:]})
		mv.program.jit_body, mv.program.jit_init = sb, si
		for v in 0 ..< 8 {
			testing.expectf(
				t,
				transmute([4]u32)pos_j[v] == transmute([4]u32)pos_i[v],
				"vert in-bounds pos mismatch v=%d: jit=%08x interp=%08x",
				v, transmute([4]u32)pos_j[v], transmute([4]u32)pos_i[v],
			)
		}
		for f in 0 ..< 8 * 8 {
			testing.expectf(
				t,
				transmute(u32)var_j[f] == transmute(u32)var_i[f],
				"vert in-bounds varying mismatch f=%d: jit=%08x interp=%08x",
				f, transmute(u32)var_j[f], transmute(u32)var_i[f],
			)
		}

		// Run full+partial batches (13), then smaller partial counts (7, 5, 3, 1) reusing scratch
		// so inactive lanes retain previous batch indices without faulting or diverging.
		for count in ([?]int{13, 7, 5, 3, 1}) {
			run_vertex(&mv.program, uniforms, nil, count, pos_j[:count], var_j[:count * 8], &scratch, {spans = spans[:]})
			mv.program.jit_body, mv.program.jit_init = nil, nil
			run_vertex(&mv.program, uniforms, nil, count, pos_i[:count], var_i[:count * 8], &scratch, {spans = spans[:]})
			mv.program.jit_body, mv.program.jit_init = sb, si

			for v in 0 ..< count {
				testing.expectf(
					t,
					transmute([4]u32)pos_j[v] == transmute([4]u32)pos_i[v],
					"vert pos mismatch count=%d v=%d: jit=%08x interp=%08x",
					count, v, transmute([4]u32)pos_j[v], transmute([4]u32)pos_i[v],
				)
			}
			for f in 0 ..< count * 8 {
				testing.expectf(
					t,
					transmute(u32)var_j[f] == transmute(u32)var_i[f],
					"vert varying mismatch count=%d f=%d: jit=%08x interp=%08x",
					count, f, transmute(u32)var_j[f], transmute(u32)var_i[f],
				)
			}
		}
	}

	// 2. Fragment shader: exact lane-by-lane control (n = 1, 2, 3, 4) covering
	//    straddling OOB, exact len boundary, 2^32 wraparound, empty/missing bindings,
	//    uniform OOB/wrap fallback, and partial-width renders.
	fsrc := `#version 310 es
precision highp float;
struct Stride3 { uint x; uvec2 yz; };
push DivFragPush {
	readonly uint*    idxs;
	readonly uint*    words1;
	readonly uvec2*   words2;
	readonly uvec3*   words3;
	readonly uvec4*   words4;
	readonly Stride3* s3;
	readonly uint*    empty;
	readonly uint*    missing;
} u;
layout(location = 0) out vec4 c_out;
void main() {
	int lx = int(gl_FragCoord.x);
	int ly = int(gl_FragCoord.y);
	int lane = ly * 4 + lx;
	uint idx = u.idxs[lane & 7];

	// Divergent n = 1, 2, 3, 4 with wrapping & straddling bounds:
	uint  w1 = u.words1[idx];
	uvec2 w2 = u.words2[idx];
	uvec3 w3 = u.words3[idx];
	uvec4 w4 = u.words4[idx];

	// Divergent stride = 3 + non-zero offset (b.yz is at word offset +1):
	uvec2 s3yz = u.s3[idx].yz;
	uint  s3x  = u.s3[idx].x;

	// Uniform OOB & wraparound + empty/missing bindings:
	uvec4 uoob = u.words4[7];          // uniform index straddling end
	uvec4 uwrp = u.words4[0xFFFFFFFFu]; // uniform wrap: w=0xFFFFFFFF OOB, w+1..w+3 -> 0,1,2
	uint  m0 = u.empty[idx] ^ u.missing[idx];

	uvec4 res = w4
		^ uvec4(w3, w1)
		^ uvec4(w2, s3yz)
		^ uvec4(s3x, uoob.x ^ uoob.w, uwrp.x ^ uwrp.y, m0 ^ uwrp.z ^ uwrp.w);
	c_out = uintBitsToFloat(res);
}`
	mf, ferrs, fok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "divergent frag compile: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(mf)
	if fok {
		expect_spirv_v13(t, "a64_div_frag", mf.spirv)
		expect_jit(t, &mf.program, "a64_div_frag")

		// Backing storage with sentinel 0xDEAD_BEEF words immediately after len.
		BACK :: 48
		w1_back, w2_back, w3_back, w4_back, s3_back: [BACK]u32
		for i in 0 ..< BACK {
			w1_back[i] = 0xDEAD_BEEF
			w2_back[i] = 0xDEAD_BEEF
			w3_back[i] = 0xDEAD_BEEF
			w4_back[i] = 0xDEAD_BEEF
			s3_back[i] = 0xDEAD_BEEF
		}
		// Pick lengths that exercise straddling inside each vector width:
		// words1: 11 words; words2: 19 words (9 elems + 1 straddling word at index 9);
		// words3: 29 words (9 elems + 2 straddling words at index 9);
		// words4: 30 words (7 elems + 2 straddling words at index 7).
		// Wait: note uvec2/uvec3/uvec4 pointer element stride in words matches rows = 2,3,4.
		W1_LEN :: 11
		W2_LEN :: 19
		W3_LEN :: 29
		W4_LEN :: 30
		S3_LEN :: 17
		for i in 0 ..< W4_LEN {
			u := u32(i + 1)
			if i < W1_LEN { w1_back[i] = 0x1100_0000 + u }
			if i < W2_LEN { w2_back[i] = 0x2200_0000 + u * 3 }
			if i < W3_LEN { w3_back[i] = 0x3300_0000 + u * 5 }
			w4_back[i] = 0x4400_0000 + u * 7
			if i < S3_LEN { s3_back[i] = 0x5500_0000 + u * 11 }
		}

		// 8 divergent indices matching tricky wrap/boundary spots across word strides:
		// lane 0: 1 (in bounds everywhere)
		// lane 1: 7 (straddles W4_LEN=30: words 28,29 valid; 30,31 OOB -> 0)
		// lane 2: 9 (exact OOB for s3 stride 3: 27>=17; straddles W2_LEN=19 and W3_LEN=29)
		// lane 3: 5 (straddles S3_LEN=17: words 15,16 valid; word 17 OOB -> 0)
		// lane 4: 0xFFFF_FFFF (word 0 OOB, wraps cleanly in 32 bits for n=2,3,4!)
		// lane 5: 0x5555_5556 (stride 3 * 0x5555_5556 = 2 mod 2^32!)
		// lane 6: 0xFFFF_FFFE (for n=4: words 0xFFFF_FFFE, 0xFFFF_FFFF OOB; 0, 1 valid!)
		// lane 7: 11 (exact W1_LEN=11 off-by-one boundary!)
		idxs := [8]u32{1, 7, 9, 5, 0xFFFF_FFFF, 0x5555_5556, 0xFFFF_FFFE, 11}
		empty_sentinel := [1]u32{0xDEAD_BEEF}

		DivFragPush :: struct {
			idxs, words1, words2, words3, words4, s3, empty, missing: u64,
		}
		pb := DivFragPush {
			idxs    = 0x1000_0000,
			words1  = 0x2000_0000,
			words2  = 0x3000_0000,
			words3  = 0x4000_0000,
			words4  = 0x5000_0000,
			s3      = 0x6000_0000,
			empty   = 0x7000_0000,
			missing = 0,
		}
		spans := [7]Gpu_Span {
			{base = pb.idxs, bytes = slice.bytes_from_ptr(&idxs[0], size_of(idxs))},
			{base = pb.words1, bytes = slice.bytes_from_ptr(&w1_back[0], W1_LEN * 4)},
			{base = pb.words2, bytes = slice.bytes_from_ptr(&w2_back[0], W2_LEN * 4)},
			{base = pb.words3, bytes = slice.bytes_from_ptr(&w3_back[0], W3_LEN * 4)},
			{base = pb.words4, bytes = slice.bytes_from_ptr(&w4_back[0], W4_LEN * 4)},
			{base = pb.s3, bytes = slice.bytes_from_ptr(&s3_back[0], S3_LEN * 4)},
			{base = pb.empty, bytes = slice.bytes_from_ptr(&empty_sentinel[0], 0)},
		}
		uniforms := slice.bytes_from_ptr(&pb, size_of(DivFragPush))

		scratch: Scratch
		defer scratch_destroy(&scratch)

		// Test full 4x2 (1 full 8-lane batch) and partial sizes (1x1, 3x1, 5x1, 7x1).
		sizes := [?][2]int{{4, 2}, {1, 1}, {3, 1}, {5, 1}, {7, 1}}
		for sz in sizes {
			w, h := sz.x, sz.y
			out_j := make([][4]f32, w * h, context.temp_allocator)
			out_i := make([][4]f32, w * h, context.temp_allocator)
			run_f32(&mf.program, uniforms, w, h, out_j, &scratch, {spans = spans[:]})
			sb, si := mf.program.jit_body, mf.program.jit_init
			mf.program.jit_body, mf.program.jit_init = nil, nil
			run_f32(&mf.program, uniforms, w, h, out_i, &scratch, {spans = spans[:]})
			mf.program.jit_body, mf.program.jit_init = sb, si

			for px in 0 ..< w * h {
				testing.expectf(
					t,
					transmute([4]u32)out_j[px] == transmute([4]u32)out_i[px],
					"frag %dx%d px=%d mismatch: jit=%08x interp=%08x",
					w, h, px, transmute([4]u32)out_j[px], transmute([4]u32)out_i[px],
				)
			}
		}

		// Explicit golden check on lane 4 (0xFFFF_FFFF) and lane 7 (exact len 11):
		// On 4x2, lane 4 is (x=0, y=1) -> px = 4, lane 7 is (x=3, y=1) -> px = 7.
		out_chk: [8][4]f32
		run_f32(&mf.program, uniforms, 4, 2, out_chk[:], &scratch, {spans = spans[:]})
		// Check directly against expected non-zero results to ensure optimizer/mask didn't zero everything.
		// At lane 0 (idx=1): w1=w1_back[1]=0x1100_0002 (non-zero!).
		px0 := transmute([4]u32)out_chk[0]
		testing.expect(t, px0 != [4]u32{}, "expected non-zero pixel at lane 0")
		// At lane 4 (idx=0xFFFF_FFFF): word4[0xFFFF_FFFF] -> (0, w4[0], w4[1], w4[2]).
		// word3[0xFFFF_FFFF] -> (0, w3[0], w3[1]). word2[0xFFFF_FFFF] -> (0, w2[0]). word1[0xFFFF_FFFF] -> 0.
		// Confirm lane 4 got wrapped non-zero values rather than all-zero!
		px4 := transmute([4]u32)out_chk[4]
		testing.expect(t, px4 != [4]u32{}, "expected wrapped words at lane 4 (0xFFFF_FFFF)")
	}
}

@(test)
test_jit_a64_high_slot_ptr_frag :: proc(t: ^testing.T) {
	// Fragment shader reading large whole-element pointee structs into locals
	// (~1000+ words each), pushing body slots past slot 2048 so arm64
	// high-slot addressing and an early-epilogue discard path are exercised.
	BigMat :: struct {
		pad0:   [256][4]f32,
		color:  [4]f32,
		pad1:   [12][4]f32,
		params: [4][4]f32,
		scale:  f32,
		bias:   f32,
		tint:   [2]f32,
	}
	BigFrame :: struct {
		pad0:   [256][4]f32,
		lights: [8][4]f32,
		pad1:   [16][4]f32,
		cutoff: f32,
		gain:   f32,
		offset: [2]f32,
	}
	Push :: struct {
		mat:   u64,
		frame: u64,
	}

	fsrc := `#version 310 es
precision highp float;
struct BigMat {
	vec4 pad0[256];
	vec4 color;
	vec4 pad1[12];
	vec4 params[4];
	float scale;
	float bias;
	vec2 tint;
};
struct BigFrame {
	vec4 pad0[256];
	vec4 lights[8];
	vec4 pad1[16];
	float cutoff;
	float gain;
	vec2 offset;
};
push HiSlotPush {
	readonly BigMat*   mat;
	readonly BigFrame* frame;
} u;
layout(location = 0) out vec4 fragColor;
void main() {
	vec2 p = gl_FragCoord.xy;
	BigMat m = u.mat[0];
	BigFrame f = u.frame[0];
	if (p.x + p.y < f.cutoff) {
		discard;
	}
	vec4 acc = m.color * m.scale + vec4(m.bias, m.tint, 0.0);
	acc += m.params[0] * 0.5 + m.params[1] * 0.25;
	acc += m.params[2] * 0.125 + m.params[3] * 0.0625;
	acc += f.lights[0] * 0.1 + f.lights[1] * 0.2;
	acc += f.lights[2] * 0.15 + f.lights[3] * 0.05;
	acc += f.lights[4] * 0.12 + f.lights[5] * 0.08;
	acc += f.lights[6] * 0.04 + f.lights[7] * 0.02;
	acc += vec4(p.x * 0.05, p.y * 0.07, f.offset.x, f.offset.y);
	int pi = int(p.x) & 255;
	acc += m.pad0[pi] * 0.001 + f.pad0[pi] * 0.001;
	fragColor = acc * f.gain;
}`

	mf, errs, ok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "high_slot_ptr frag compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(mf)
	if !ok {
		return
	}
	expect_spirv_v13(t, "a64_high_slot_ptr_frag", mf.spirv)
	expect_jit(t, &mf.program, "a64_high_slot_ptr_frag")
	testing.expectf(t, mf.program.num_slots > 2048, "expected num_slots > 2048, got %d", mf.program.num_slots)

	mat := BigMat {
		color = {0.3, 0.5, 0.7, 0.9},
		params = {
			{0.2, 0.4, 0.6, 0.8},
			{0.1, 0.3, 0.5, 0.7},
			{0.4, 0.2, 0.8, 0.6},
			{0.5, 0.5, 0.25, 0.75},
		},
		scale = 1.25,
		bias  = 0.05,
		tint  = {0.15, 0.25},
	}
	frame := BigFrame {
		lights = {
			{0.1, 0.2, 0.3, 0.4},
			{0.2, 0.1, 0.4, 0.3},
			{0.3, 0.4, 0.1, 0.2},
			{0.4, 0.3, 0.2, 0.1},
			{0.5, 0.2, 0.1, 0.3},
			{0.2, 0.5, 0.3, 0.1},
			{0.1, 0.3, 0.5, 0.2},
			{0.3, 0.1, 0.2, 0.5},
		},
		cutoff = 3.0,
		gain   = 0.8,
		offset = {0.11, 0.22},
	}
	pb := Push{mat = 0x1000_0000, frame = 0x2000_0000}
	spans := [2]Gpu_Span {
		{base = pb.mat, bytes = slice.bytes_from_ptr(&mat, size_of(mat))},
		{base = pb.frame, bytes = slice.bytes_from_ptr(&frame, size_of(frame))},
	}
	uniforms := slice.bytes_from_ptr(&pb, size_of(Push))

	scratch: Scratch
	defer scratch_destroy(&scratch)

	W, H :: 8, 4
	out_j, out_i: [W * H][4]f32
	run_f32(&mf.program, uniforms, W, H, out_j[:], &scratch, {spans = spans[:]})
	sb, si := mf.program.jit_body, mf.program.jit_init
	mf.program.jit_body, mf.program.jit_init = nil, nil
	run_f32(&mf.program, uniforms, W, H, out_i[:], &scratch, {spans = spans[:]})
	mf.program.jit_body, mf.program.jit_init = sb, si

	for px in 0 ..< W * H {
		testing.expectf(
			t,
			transmute([4]u32)out_j[px] == transmute([4]u32)out_i[px],
			"high_slot_ptr px=%d mismatch: jit=%v interp=%v",
			px, out_j[px], out_i[px],
		)
	}
	// Pixel (0, 0) discards; pixel (4, 2) is non-zero.
	testing.expect_value(t, transmute([4]u32)out_j[0], [4]u32{})
	testing.expect(t, transmute([4]u32)out_j[2 * W + 4] != [4]u32{}, "expected non-zero shaded pixel")
}

@(test)
test_oplat_ptr_field_read :: proc(t: ^testing.T) {
	// 1. Field reads through a pointer at both constant and dynamic element
	// indices (nested structs, array indexing, matrix columns, consecutive
	// and non-contiguous swizzles, scalar swizzles, and whole-element reads):
	// JIT vs interpreter bit-for-bit.
	Inner :: struct {
		val:   [4]f32,
		scale: f32,
	}
	Item :: struct {
		pad:    [16][4]f32,
		nested: Inner,
		arr:    [3][4]f32,
		mat:    matrix[4, 4]f32,
		gain:   f32,
		tag:    i32,
	}
	Push :: struct {
		items: u64,
		count: i32,
	}

	fsrc := `#version 310 es
precision highp float;
struct Inner {
	vec4 val;
	float scale;
};
struct Item {
	vec4 pad[16];
	Inner nested;
	vec4 arr[3];
	mat4 mat;
	float gain;
	int tag;
};
push PtrFieldPush {
	readonly Item* items;
	int count;
} u;
layout(location = 0) out vec4 fragColor;
void main() {
	int dyn_i = int(gl_FragCoord.x) % (u.count + 1); // includes out-of-bounds u.count
	int dyn_j = int(gl_FragCoord.y) & 3;
	vec4 a = u.items[0].nested.val * u.items[0].nested.scale;
	vec3 b = u.items[0].arr[2].rgb + u.items[0].arr[dyn_j].zyx;
	vec3 c = u.items[dyn_i].nested.val.xyz + u.items[dyn_i].arr[dyn_j].xwz.xxy;
	float d = u.items[dyn_i].mat[dyn_j].w + float(u.items[dyn_i].tag) * 0.01;
	vec3 e = u.items[0].gain.xxx * 0.5;
	Item whole = u.items[dyn_i];
	fragColor = (a + vec4(b, d) + vec4(c + e, whole.nested.scale)) * 0.25 + whole.mat[1] * 0.1;
}`

	mf, errs, ok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "ptr_field_read compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(mf)
	if !ok {
		return
	}
	expect_spirv_v13(t, "oplat_ptr_field_read", mf.spirv)
	expect_jit(t, &mf.program, "oplat_ptr_field_read")

	items := [2]Item {
		{
			nested = {val = {0.2, 0.4, 0.6, 0.8}, scale = 1.5},
			arr    = {{0.1, 0.2, 0.3, 0.4}, {0.5, 0.6, 0.7, 0.8}, {0.9, 0.3, 0.1, 0.2}},
			mat    = matrix[4, 4]f32{
				1, 0, 0, 0.4,
				0, 1, 0, 0.5,
				0, 0, 1, 0.6,
				0.1, 0.2, 0.3, 1,
			},
			gain   = 0.75,
			tag    = 7,
		},
		{
			nested = {val = {0.9, 0.2, 0.5, 0.3}, scale = 0.5},
			arr    = {{0.8, 0.4, 0.2, 0.1}, {0.3, 0.7, 0.5, 0.9}, {0.2, 0.8, 0.4, 0.6}},
			mat    = matrix[4, 4]f32{
				2, 0, 0, 0.1,
				0, 2, 0, 0.2,
				0, 0, 2, 0.3,
				0.25, 0.5, 0.75, 1,
			},
			gain   = 0.25,
			tag    = 13,
		},
	}
	pb := Push{items = 0x1000_0000, count = 2}
	spans := [1]Gpu_Span{{base = pb.items, bytes = slice.bytes_from_ptr(&items[0], size_of(items))}}
	uniforms := slice.bytes_from_ptr(&pb, size_of(Push))

	scratch: Scratch
	defer scratch_destroy(&scratch)

	W, H :: 8, 4
	out_j, out_i: [W * H][4]f32
	run_f32(&mf.program, uniforms, W, H, out_j[:], &scratch, {spans = spans[:]})
	sb, si := mf.program.jit_body, mf.program.jit_init
	mf.program.jit_body, mf.program.jit_init = nil, nil
	run_f32(&mf.program, uniforms, W, H, out_i[:], &scratch, {spans = spans[:]})
	mf.program.jit_body, mf.program.jit_init = sb, si

	for py in 0 ..< H {
		for px_x in 0 ..< W {
			px := py * W + px_x
			testing.expectf(
				t,
				transmute([4]u32)out_j[px] == transmute([4]u32)out_i[px],
				"ptr_field_read px=%d mismatch: jit=%v interp=%v",
				px, out_j[px], out_i[px],
			)
			dyn_i := px_x % (int(pb.count) + 1)
			dyn_j := py & 3
			clamp_j := clamp(dyn_j, 0, 2)
			it := items[dyn_i] if dyn_i < len(items) else Item{}
			a := items[0].nested.val * items[0].nested.scale
			b := [3]f32{items[0].arr[2].r, items[0].arr[2].g, items[0].arr[2].b} +
			     [3]f32{items[0].arr[clamp_j].z, items[0].arr[clamp_j].y, items[0].arr[clamp_j].x}
			xwz := [3]f32{it.arr[clamp_j].x, it.arr[clamp_j].w, it.arr[clamp_j].z}
			c := [3]f32{it.nested.val.x, it.nested.val.y, it.nested.val.z} + [3]f32{xwz[0], xwz[0], xwz[1]}
			d := it.mat[3, dyn_j] + f32(it.tag) * 0.01
			e := [3]f32{items[0].gain, items[0].gain, items[0].gain} * 0.5
			sum := a + [4]f32{b[0], b[1], b[2], d} + [4]f32{c[0] + e[0], c[1] + e[1], c[2] + e[2], it.nested.scale}
			mat_col1 := [4]f32{it.mat[0, 1], it.mat[1, 1], it.mat[2, 1], it.mat[3, 1]}
			ref := sum * 0.25 + mat_col1 * 0.1
			for k in 0 ..< 4 {
				testing.expectf(
					t,
					abs(out_j[px][k] - ref[k]) < 1e-5,
					"ptr_field_read (%d,%d)[%d] wrong value: got=%v want=%v",
					px_x, py, k, out_j[px], ref,
				)
			}
		}
	}
	testing.expect(t, transmute([4]u32)out_j[0] != [4]u32{}, "expected non-zero pixel at (0, 0)")
	testing.expect(t, transmute([4]u32)out_j[0] != transmute([4]u32)out_j[2], "expected out-of-bounds dyn_i pixel to differ")

	// 2. Single-field read allocates only that field's slots (both Push_Ptr
	// and SDL_GPU storage buffer), not the whole struct.
	single_push := `#version 310 es
precision highp float;
struct Huge {
	vec4 pad0[64];
	vec4 val;
	float scalar_v;
	vec4 pad1[64];
};
push SinglePush {
	readonly Huge* h;
} u;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = u.h[0].val;
}`
	ms, errs2, ok2 := compile(single_push, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok2, "single_push compile: %s", format_errors(errs2, context.temp_allocator))
	defer destroy(ms)
	if ok2 {
		lb_words := 0
		for in_ in ms.program.code {
			if in_.op == .Load_Buf {
				lb_words += int(in_.n)
			}
		}
		testing.expectf(t, ms.program.num_slots <= 32, "expected single push field num_slots <= 32, got %d", ms.program.num_slots)
		testing.expectf(t, lb_words == 4, "expected single push field Load_Buf words == 4, got %d", lb_words)
	}

	single_sdl := `#version 310 es
precision highp float;
struct Pad4 { vec4 a, b, c, d; };
struct Pad16 { Pad4 p0, p1, p2, p3; };
struct Huge {
	Pad16 p0, p1, p2, p3;
	vec4 val;
	float scalar_v;
	Pad16 p4;
};
layout(std430) readonly buffer Rows { Huge rows[]; };
layout(location = 0) out vec4 fragColor;
void main() {
	int idx = int(gl_FragCoord.x);
	fragColor = vec4(rows[idx].scalar_v);
}`
	mb, errs3, ok3 := compile(single_sdl, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu})
	testing.expectf(t, ok3, "single_sdl compile: %s", format_errors(errs3, context.temp_allocator))
	defer destroy(mb)
	if ok3 {
		lb_words := 0
		for in_ in mb.program.code {
			if in_.op == .Load_Buf {
				lb_words += int(in_.n)
			}
		}
		testing.expectf(t, mb.program.num_slots <= 32, "expected single buffer field num_slots <= 32, got %d", mb.program.num_slots)
		testing.expectf(t, lb_words == 1, "expected single buffer field Load_Buf words == 1, got %d", lb_words)
	}
}

@(test)
test_jit_a64_moderate_slot_ptr_frag :: proc(t: ^testing.T) {
	// Field-read-shaped fragment shader with moderate slot count (150..400).
	ModData :: struct {
		pad0:    [16][4]f32,
		weights: [16][4]f32,
		pad1:    [16][4]f32,
		tint:    [4]f32,
		gain:    f32,
	}
	Push :: struct {
		data: u64,
	}

	fsrc := `#version 310 es
precision highp float;
struct ModData {
	vec4 pad0[16];
	vec4 weights[16];
	vec4 pad1[16];
	vec4 tint;
	float gain;
};
push ModPush {
	readonly ModData* data;
} u;
layout(location = 0) out vec4 fragColor;
void main() {
	vec2 p = gl_FragCoord.xy * 0.1;
	vec4 w0  = u.data[0].weights[0]  + vec4(p.x, p.y, 0.1, 0.2);
	vec4 w1  = u.data[0].weights[1]  + vec4(p.y, p.x, 0.2, 0.1);
	vec4 w2  = u.data[0].weights[2]  * 0.5 + w0 * 0.25;
	vec4 w3  = u.data[0].weights[3]  * 0.5 + w1 * 0.25;
	vec4 w4  = u.data[0].weights[4]  + w2 * 0.5;
	vec4 w5  = u.data[0].weights[5]  + w3 * 0.5;
	vec4 w6  = u.data[0].weights[6]  + w4 * 0.5;
	vec4 w7  = u.data[0].weights[7]  + w5 * 0.5;
	vec4 w8  = u.data[0].weights[8]  + w6 * 0.5;
	vec4 w9  = u.data[0].weights[9]  + w7 * 0.5;
	vec4 w10 = u.data[0].weights[10] + w8 * 0.5;
	vec4 w11 = u.data[0].weights[11] + w9 * 0.5;
	vec4 w12 = u.data[0].weights[12] + w10 * 0.5;
	vec4 w13 = u.data[0].weights[13] + w11 * 0.5;
	vec4 w14 = u.data[0].weights[14] + w12 * 0.5;
	vec4 w15 = u.data[0].weights[15] + w13 * 0.5;
	vec4 mix_a = (w0 + w1 + w2 + w3) * 0.1 + (w4 + w5 + w6 + w7) * 0.08;
	vec4 mix_b = (w8 + w9 + w10 + w11) * 0.06 + (w12 + w13 + w14 + w15) * 0.04;
	vec4 s = sin(mix_a) + cos(mix_b) + u.data[0].tint * 0.1;
	vec4 f = fract(mix_a * 0.7 + mix_b * 0.3) * u.data[0].gain;
	fragColor = s * 0.25 + f * 0.25 + w0 * 0.05 + w15 * 0.05;
}`

	mf, errs, ok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "moderate_slot_ptr compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(mf)
	if !ok {
		return
	}
	expect_spirv_v13(t, "a64_moderate_slot_ptr_frag", mf.spirv)
	expect_jit(t, &mf.program, "a64_moderate_slot_ptr_frag")
	testing.expectf(t, mf.program.num_slots >= 150 && mf.program.num_slots <= 400,
		"expected num_slots in [150, 400], got %d", mf.program.num_slots)

	md := ModData{
		tint = {0.2, 0.4, 0.6, 0.8},
		gain = 1.15,
	}
	for i in 0 ..< 16 {
		f := f32(i + 1) * 0.05
		md.weights[i] = {f, f * 1.1, f * 0.9, 0.25 + f * 0.5}
	}
	pb := Push{data = 0x1000_0000}
	spans := [1]Gpu_Span{{base = pb.data, bytes = slice.bytes_from_ptr(&md, size_of(md))}}
	uniforms := slice.bytes_from_ptr(&pb, size_of(Push))

	scratch: Scratch
	defer scratch_destroy(&scratch)

	W, H :: 8, 4
	out_j, out_i: [W * H][4]f32
	run_f32(&mf.program, uniforms, W, H, out_j[:], &scratch, {spans = spans[:]})
	sb, si := mf.program.jit_body, mf.program.jit_init
	mf.program.jit_body, mf.program.jit_init = nil, nil
	run_f32(&mf.program, uniforms, W, H, out_i[:], &scratch, {spans = spans[:]})
	mf.program.jit_body, mf.program.jit_init = sb, si

	for px in 0 ..< W * H {
		testing.expectf(
			t,
			transmute([4]u32)out_j[px] == transmute([4]u32)out_i[px],
			"moderate_slot_ptr px=%d mismatch: jit=%v interp=%v",
			px, out_j[px], out_i[px],
		)
	}
	testing.expect(t, transmute([4]u32)out_j[0] != [4]u32{}, "expected non-zero pixel")
	testing.expect(t, transmute([4]u32)out_j[0] != transmute([4]u32)out_j[1], "expected spatial variation")
}

@(test)
test_oplat_ptr_field_eval_order :: proc(t: ^testing.T) {
	// Field/index reads whose later index expression writes the element index
	// (including stride_words == 1 scalar pointer reads and nested dynamic steps),
	// plus element index post-increment visible to the inner index.
	Item :: struct {
		arr: [4][4]f32,
		mat: matrix[4, 4]f32,
	}
	Push :: struct {
		items:   u64,
		scalars: u64,
	}

	fsrc := `#version 310 es
precision highp float;
struct Item {
	vec4 arr[4];
	mat4 mat;
};
push EvalOrderPush {
	readonly Item*  items;
	readonly float* scalars;
} u;
layout(location = 0) out vec4 fragColor;
void main() {
	int start = int(gl_FragCoord.x) & 1;
	int i = start;
	float a = u.items[i].arr[i++].x;
	float b = u.items[i++].arr[i].y;
	int s = start;
	float c = u.scalars[s].xxxx[s++];
	int j = int(gl_FragCoord.y) & 1;
	int k = start;
	float d = u.items[j].mat[k][k++];
	fragColor = vec4(a + float(i) * 0.01, b + float(s) * 0.01, c, d + float(k) * 0.01);
}`

	mf, errs, ok := compile(fsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "ptr_field_eval_order compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(mf)
	if !ok {
		return
	}
	expect_spirv_v13(t, "oplat_ptr_field_eval_order", mf.spirv)
	expect_jit(t, &mf.program, "oplat_ptr_field_eval_order")

	items := [4]Item {
		{
			arr = {{1.1, 1.2, 1.3, 1.4}, {2.1, 2.2, 2.3, 2.4}, {3.1, 3.2, 3.3, 3.4}, {4.1, 4.2, 4.3, 4.4}},
			mat = matrix[4, 4]f32{
				0.10, 0.20, 0.30, 0.40,
				0.11, 0.21, 0.31, 0.41,
				0.12, 0.22, 0.32, 0.42,
				0.13, 0.23, 0.33, 0.43,
			},
		},
		{
			arr = {{5.1, 5.2, 5.3, 5.4}, {6.1, 6.2, 6.3, 6.4}, {7.1, 7.2, 7.3, 7.4}, {8.1, 8.2, 8.3, 8.4}},
			mat = matrix[4, 4]f32{
				0.50, 0.60, 0.70, 0.80,
				0.51, 0.61, 0.71, 0.81,
				0.52, 0.62, 0.72, 0.82,
				0.53, 0.63, 0.73, 0.83,
			},
		},
		{
			arr = {{9.1, 9.2, 9.3, 9.4}, {10.1, 10.2, 10.3, 10.4}, {11.1, 11.2, 11.3, 11.4}, {12.1, 12.2, 12.3, 12.4}},
		},
		{},
	}
	scalars := [4]f32{0.9, 1.9, 2.9, 3.9}
	pb := Push{items = 0x1000_0000, scalars = 0x2000_0000}
	spans := [2]Gpu_Span {
		{base = pb.items, bytes = slice.bytes_from_ptr(&items[0], size_of(items))},
		{base = pb.scalars, bytes = slice.bytes_from_ptr(&scalars[0], size_of(scalars))},
	}
	uniforms := slice.bytes_from_ptr(&pb, size_of(Push))

	scratch: Scratch
	defer scratch_destroy(&scratch)

	W, H :: 8, 4
	out_j, out_i: [W * H][4]f32
	run_f32(&mf.program, uniforms, W, H, out_j[:], &scratch, {spans = spans[:]})
	sb, si := mf.program.jit_body, mf.program.jit_init
	mf.program.jit_body, mf.program.jit_init = nil, nil
	run_f32(&mf.program, uniforms, W, H, out_i[:], &scratch, {spans = spans[:]})
	mf.program.jit_body, mf.program.jit_init = sb, si

	for py in 0 ..< H {
		for px_x in 0 ..< W {
			px := py * W + px_x
			testing.expectf(
				t,
				transmute([4]u32)out_j[px] == transmute([4]u32)out_i[px],
				"eval_order px=%d mismatch: jit=%v interp=%v",
				px, out_j[px], out_i[px],
			)
			start := px_x & 1
			i := start
			elem_a := i
			arr_a := i
			i += 1
			a := items[elem_a].arr[arr_a].x
			elem_b := i
			i += 1
			arr_b := i
			b := items[elem_b].arr[arr_b].y
			s := start
			elem_c := s
			s += 1
			c := scalars[elem_c]
			j := py & 1
			k := start
			col_d := k
			row_d := k
			k += 1
			d := items[j].mat[row_d, col_d]
			ref := [4]f32{a + f32(i) * 0.01, b + f32(s) * 0.01, c, d + f32(k) * 0.01}
			for comp in 0 ..< 4 {
				testing.expectf(
					t,
					abs(out_j[px][comp] - ref[comp]) < 1e-5,
					"eval_order (%d,%d)[%d] got=%v want=%v",
					px_x, py, comp, out_j[px], ref,
				)
			}
		}
	}
}

// Inspects PhysicalStorageBuffer OpLoad instructions in SPIR-V: confirms no Int64 capability,
// and records the vector width (2, 3, or 4) of every vector OpLoad whose source is a PSB pointer.
@(private = "file")
spirv_psb_wide_loads :: proc(words: []u32) -> (has_int64: bool, widths: [5]int) {
	vec_widths := make(map[u32]int, context.temp_allocator)
	psb_ptr_types := make(map[u32]bool, context.temp_allocator)
	psb_ptrs := make(map[u32]bool, context.temp_allocator)
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := u16(words[i] & 0xffff)
		if wc <= 0 {
			break
		}
		switch op {
		case 17: // OpCapability
			if wc >= 2 && words[i + 1] == 11 { // Int64
				has_int64 = true
			}
		case 23: // OpTypeVector id comp count
			if wc >= 4 && words[i + 3] <= 4 {
				vec_widths[words[i + 1]] = int(words[i + 3])
			}
		case 32: // OpTypePointer id sc base
			if wc >= 4 && words[i + 2] == SC_PHYSICAL_STORAGE_BUFFER {
				psb_ptr_types[words[i + 1]] = true
			}
		case 65: // OpAccessChain rtype rid base ...
			if wc >= 4 && psb_ptr_types[words[i + 1]] {
				psb_ptrs[words[i + 2]] = true
			}
		case 61: // OpLoad rtype rid ptr ...
			if wc >= 4 && psb_ptrs[words[i + 3]] {
				w := vec_widths[words[i + 1]]
				if w >= 2 && w <= 4 {
					widths[w] += 1
				} else {
					widths[1] += 1
				}
			}
		}
		i += wc
	}
	return
}

// Oplat SPIR-V emits single wide OpLoad Aligned 4 instructions through typed PhysicalStorageBuffer
// blocks without Int64 capability across vertex, fragment, and compute stages.
@(test)
test_oplat_wide_psb_loads :: proc(t: ^testing.T) {
	vert_src := `#version 300 es
struct Vert { float tag; vec4 pos; vec3 nrm; vec2 uv; };
push Push { readonly Vert* verts; readonly mat4* mats; int mat_idx; } u;
layout(location = 0) out vec4 v_out;
void main() {
	int vid = gl_VertexID;
	vec4 p = u.verts[vid].pos;
	vec3 n = u.verts[vid].nrm;
	vec2 uv = u.verts[vid].uv;
	vec4 c1 = u.mats[u.mat_idx][1];
	gl_Position = p + vec4(n, uv.x) + c1;
	v_out = u.verts[vid].tag.xxxx + uv.xyxy;
}`
	frag_src := `#version 300 es
precision highp float;
struct Item { float tag; vec4 col; float mid; vec3 nrm; vec2 uv; float arr[4]; };
struct Mat { texture2D tex; };
push Push { readonly Item* items; readonly Mat* mat; readonly mat2* m2s; readonly mat3* m3s; readonly mat4* m4s; sampler smp; uint idx; } u;
layout(location = 0) in vec4 v_out;
out vec4 frag_col;
void main() {
	int i = int(gl_FragCoord.x) & 3;
	int j = int(gl_FragCoord.y) & 3;
	Item it = u.items[i];
	vec3 rgb = u.items[i].col.rgb;
	vec3 zyx = u.items[i].col.zyx;
	float a = u.items[i].col.a;
	vec2 nxy = u.items[i].nrm.xy;
	float comp = u.items[i].col.xy[j & 1];
	float arrv = u.items[i].arr[j];
	vec4 tx = it.tag.xxxx + u.items[i].tag.xxxx;
	vec2 c2 = u.m2s[i][1];
	vec3 c3 = u.m3s[i][2];
	mat3 m3w = u.m3s[0];
	vec4 c4 = u.m4s[0][3];
	vec4 smp_c = texture(u.mat[0].tex, u.smp, u.items[i].uv);
	frag_col = vec4(rgb + zyx + m3w * c3, a + comp + arrv) + v_out + tx + vec4(c2, nxy) + c4 + smp_c;
}`
	comp_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 1) in;
struct RW { vec4 v; int count; uint ucount; };
push Push { readonly vec4* ro; RW* rw; writeonly vec4* wo; } u;
void main() {
	uint id = gl_GlobalInvocationID.x;
	vec4 v = u.ro[id];
	u.rw[id].v = v * 2.0;
	u.wo[id] = u.rw[id].v;
	u.wo[id + 1u].xw = v.yz;
	atomicAdd(u.rw[id].count, 1);
	atomicAdd(u.rw[id].ucount, 2u);
}`

	cases := [3]struct {
		name:  string,
		stage: Stage,
		src:   string,
		need:  [3]bool, // need vec2, vec3, vec4 wide PSB loads
	}{
		{"vert", .Vertex, vert_src, {true, true, true}},
		{"frag", .Fragment, frag_src, {true, true, true}},
		{"comp", .Compute, comp_src, {false, false, true}},
	}
	for c in cases {
		m, errs, ok := compile(c.src, {profile = .Glsl, stage = c.stage, layout = .Oplat})
		defer destroy(m)
		testing.expectf(t, ok && len(errs) == 0, "%s: compile failed: %s", c.name, format_errors(errs, context.temp_allocator))
		if !ok {
			continue
		}
		expect_spirv_v13(t, c.name, m.spirv)
		_, all_aligned := spirv_psb_loads_aligned(m.spirv)
		testing.expectf(t, all_aligned, "%s: expected Aligned 4 on every PSB OpLoad", c.name)
		has_i64, widths := spirv_psb_wide_loads(m.spirv)
		testing.expectf(t, !has_i64, "%s: unexpected OpCapability Int64", c.name)
		if c.need[0] {
			testing.expectf(t, widths[2] > 0, "%s: expected wide vec2 PSB OpLoad, got %v", c.name, widths)
		}
		if c.need[1] {
			testing.expectf(t, widths[3] > 0, "%s: expected wide vec3 PSB OpLoad, got %v", c.name, widths)
		}
		if c.need[2] {
			testing.expectf(t, widths[4] > 0, "%s: expected wide vec4 PSB OpLoad, got %v", c.name, widths)
		}
	}
}

@(test)
test_oplat_typed_msl_ptrs :: proc(t: ^testing.T) {
	frag_struct_src := `#version 300 es
precision highp float;
struct Inner { vec3 p; mat3 m3; };
struct Outer { float tag; Inner sub[2]; vec4 col; vec2 uv; float arr[4]; };
struct Mat { texture2D tex; };
push Push {
	Inner inline_in;
	readonly Outer* outers;
	readonly Mat* mats;
	readonly vec3* v3s;
	sampler smp;
} u;
out vec4 frag_col;
void main() {
	int i = int(gl_FragCoord.x) & 3;
	int j = int(gl_FragCoord.y) & 3;
	Outer o = u.outers[i];
	Inner sub0 = u.outers[i].sub[j & 1];
	mat3 rm = u.outers[i].sub[0].m3;
	vec3 rgb = u.outers[i].col.rgb;
	float comp = u.outers[i].col.xy[j & 1];
	float arrv = u.outers[i].arr[j];
	vec3 v3 = u.v3s[i];
	vec4 tx = texture(u.mats[0].tex, u.smp, u.outers[i].uv);
	frag_col = vec4(rgb + sub0.p + rm * v3 + u.inline_in.p, comp + arrv + o.tag) + tx;
}`
	frag_vec_mat_src := `#version 300 es
precision highp float;
push Push {
	readonly vec2* v2s;
	readonly vec3* v3s;
	readonly vec4* v4s;
	readonly mat2* m2s;
	readonly mat3* m3s;
	readonly mat4* m4s;
} u;
out vec4 frag_col;
void main() {
	int i = int(gl_FragCoord.x) & 3;
	vec2 v2 = u.v2s[i];
	vec3 v3 = u.v3s[i];
	vec4 v4 = u.v4s[i];
	vec2 c2 = u.m2s[i][1];
	vec3 c3 = u.m3s[i][2];
	mat3 w3 = u.m3s[0];
	vec4 c4 = u.m4s[0][3];
	frag_col = vec4(w3 * (v3 + c3), 1.0) + vec4(v2, c2) + v4 + c4;
}`
	comp_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 1) in;
struct RW { vec4 v; ivec4 iv; mat3 m; int count; uint ucount; };
push Push { readonly vec4* ro; RW* rw; writeonly vec4* wo; } u;
void bump(inout vec4 x, out vec2 y) {
	x += vec4(1.0);
	y = x.zw;
}
void main() {
	uint id = gl_GlobalInvocationID.x;
	vec4 v = u.ro[id];
	u.rw[id].v = v * 2.0;
	u.rw[id].v += vec4(0.5);
	u.rw[id].m[1] = v.xyz;
	vec2 out2;
	bump(u.rw[id].v, out2);
	u.wo[id] = u.rw[id].v + out2.xyxy;
	u.wo[id + 1u].xw = v.yz;
	u.rw[id].count++;
	atomicAdd(u.rw[id].count, 1);
	atomicAdd(u.rw[id].ucount, 2u);
	atomicAdd(u.rw[id].iv.z, 3);
}`
	fixed_src := `uniform float u_gain;
uniform vec4 u_tint[2];
void mainImage(out vec4 c, in vec2 p) {
	int i = int(p.x) & 1;
	vec2 uv = p / iResolution.xy;
	c = texture(iChannel0, uv) * u_gain + u_tint[i];
}`
	empty_fixed_src := `void mainImage(out vec4 c, in vec2 p) {
	c = vec4(p, 0.0, 1.0);
}`

	fsm, fserrs, fsok := compile(frag_struct_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fsok, "frag struct compile: %s", format_errors(fserrs, context.temp_allocator))
	defer destroy(fsm)
	if fsok {
		for sub in ([?]string{
			"inline float3x3 oksl_unpack_mat3(constant packed_float3* m)",
			"inline float3x3 oksl_unpack_mat3(const device packed_float3* m)",
			"inline ok_Inner oksl_unpack_Inner(constant oksl_push_Inner& p)",
			"inline ok_Inner oksl_unpack_Inner(const device oksl_push_Inner& p)",
			"inline ok_Outer oksl_unpack_Outer(const device oksl_push_Outer& p)",
			"inline ok_Outer oksl_unpack_Outer(const device oksl_push_Outer& p)",
			"const device oksl_push_Outer* ok_outers;",
			"const device oksl_push_Mat* ok_mats;",
			"const device packed_float3* ok_v3s;",
			"oksl_unpack_mat3(u.ok_outers[",
			"float3(u.ok_v3s[",
		}) {
			testing.expectf(t, strings.contains(fsm.msl, sub), "frag struct missing %q:\n%s", sub, fsm.msl)
		}
		for bad in ([?]string{"const device uint*", "oksl_buffer_", "as_type<float>(u.ok_"}) {
			testing.expectf(t, !strings.contains(fsm.msl, bad), "frag struct unexpected %q", bad)
		}
	}

	fm, ferrs, fok := compile(frag_vec_mat_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "frag vec/mat compile: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(fm)
	if fok {
		for sub in ([?]string{
			"struct oksl_push_mat3 {",
			"packed_float3 c[3];",
			"static_assert(sizeof(oksl_push_mat3) == 36, \"\");",
			"static_assert(alignof(oksl_push_mat3) == 4, \"\");",
			"inline float3x3 oksl_unpack_mat3(const device packed_float3* m)",
			"const device packed_float2* ok_v2s;",
			"const device packed_float3* ok_v3s;",
			"const device packed_float4* ok_v4s;",
			"const device float2x2* ok_m2s;",
			"const device oksl_push_mat3* ok_m3s;",
			"const device float4x4* ok_m4s;",
		}) {
			testing.expectf(t, strings.contains(fm.msl, sub), "frag vec/mat missing %q:\n%s", sub, fm.msl)
		}
		for bad in ([?]string{"const device uint*", "oksl_buffer_", "as_type<float>(u.ok_"}) {
			testing.expectf(t, !strings.contains(fm.msl, bad), "frag vec/mat unexpected %q", bad)
		}
	}

	cm, cerrs, cok := compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "comp compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(cm)
	if cok {
		for sub in ([?]string{
			"const device packed_float4* ok_ro;",
			"device oksl_push_RW* ok_rw;",
			"device packed_float4* ok_wo;",
			"static_assert(sizeof(oksl_push_RW) == 76, \"\");",
			"static_assert(alignof(oksl_push_RW) == 4, \"\");",
			"(device atomic_int*)&(u.ok_rw[",
			"(device atomic_uint*)&(u.ok_rw[",
			"packed_float3(",
		}) {
			testing.expectf(t, strings.contains(cm.msl, sub), "comp missing %q:\n%s", sub, cm.msl)
		}
		for bad in ([?]string{"const device uint*", "device uint*", "oksl_buffer_"}) {
			testing.expectf(t, !strings.contains(cm.msl, bad), "comp unexpected %q", bad)
		}
	}

	stm, sterrs, stok := compile(fixed_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, stok, "shadertoy compile: %s", format_errors(sterrs, context.temp_allocator))
	defer destroy(stm)
	if stok {
		for sub in ([?]string{
			"struct oksl_push_Oksl_Uniforms {",
			"const device oksl_push_Oksl_Uniforms* ok_u;",
			"u.ok_u->ok_u_gain",
			"float4(u.ok_u->ok_u_tint[",
			"float3(u.ok_u->ok_iResolution)",
		}) {
			testing.expectf(t, strings.contains(stm.msl, sub), "shadertoy missing %q:\n%s", sub, stm.msl)
		}
		testing.expect(t, !strings.contains(stm.msl, "const device uint*"), "shadertoy unexpected const device uint*")
	}

	em, eerrs, eok := compile(empty_fixed_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, eok, "empty fixed compile: %s", format_errors(eerrs, context.temp_allocator))
	defer destroy(em)
	if eok {
		testing.expect(t, strings.contains(em.msl, "const device oksl_push_Oksl_Uniforms* ok_u;"), em.msl)
		testing.expect(t, !strings.contains(em.msl, "const device uint*"), "empty fixed unexpected const device uint*")
	}
}

@(test)
test_oplat_always_inline_msl :: proc(t: ^testing.T) {
	check_all_non_entry_always_inline :: proc(t: ^testing.T, label, msl: string) {
		entries := 0
		non_entries := 0
		lines := strings.split_lines(msl, context.temp_allocator)
		for line in lines {
			trimmed := strings.trim_right(line, " \t\r")
			if trimmed == "" || line[0] == '\t' || line[0] == '}' {
				continue
			}
			if !strings.contains(trimmed, "(") || !strings.contains(trimmed, "{") {
				continue
			}
			if strings.has_prefix(trimmed, "struct ") ||
			   strings.has_prefix(trimmed, "static_assert") ||
			   strings.has_prefix(trimmed, "//") ||
			   strings.has_prefix(trimmed, "#") {
				continue
			}
			if strings.has_prefix(trimmed, "vertex ") ||
			   strings.has_prefix(trimmed, "fragment ") ||
			   strings.has_prefix(trimmed, "kernel ") {
				testing.expectf(t, !strings.contains(trimmed, "__attribute__((always_inline))"), "%s entry must not have always_inline: %s", label, trimmed)
				entries += 1
				continue
			}
			testing.expectf(t, strings.contains(trimmed, "__attribute__((always_inline))"), "%s non-entry missing always_inline: %s", label, trimmed)
			testing.expectf(t, !strings.has_prefix(trimmed, "__attribute__((always_inline)) template<"), "%s attribute before template: %s", label, trimmed)
			non_entries += 1
		}
		testing.expectf(t, entries == 1, "%s expected 1 entry point, got %d", label, entries)
		testing.expectf(t, non_entries >= 20, "%s expected >= 20 non-entry functions, got %d", label, non_entries)
	}

	frag_src := `#version 300 es
precision highp float;
struct Inner { vec3 p; mat3 m; };
struct Outer { Inner a; vec4 c; texture2DArray arr; sampler smp; };
push P {
	float weights[2];
	readonly Outer* outers;
} u;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o;
float helper_a(float x) {
	return pow(x, 3.0);
}
vec4 helper_b(Inner inn, vec2 uv) {
	float w = u.weights[0] + u.weights[1];
	vec4 s = textureLod(u.outers[0].arr, u.outers[0].smp, vec3(uv, 0.0), 0.0);
	vec4 f = texelFetch(u.outers[0].arr, ivec3(0, 0, 0), 0);
	return (s + f) * helper_a(w) + vec4(inn.m * inn.p, 1.0);
}
void main() {
	o = helper_b(u.outers[0].a, v_uv) * u.outers[0].c;
}`
	mf, ferrs, fok := compile(frag_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "oplat frag compile: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(mf)
	if fok {
		expect_spirv_v13(t, "always_inline_frag", mf.spirv)
		check_all_non_entry_always_inline(t, "oplat_frag", mf.msl)
		for sub in ([?]string{
			"template<typename T, typename U> __attribute__((always_inline)) inline T oksl_mod(",
			"__attribute__((always_inline)) inline uint oksl_layer(",
			"__attribute__((always_inline)) inline float4 oksl_sample_level(",
			"__attribute__((always_inline)) inline float4 oksl_fetch_array(",
			"__attribute__((always_inline)) inline float3x3 oksl_unpack_mat3(",
			"__attribute__((always_inline)) inline ok_Inner oksl_unpack_Inner(",
			"__attribute__((always_inline)) inline ok_Outer oksl_unpack_Outer(",
			"__attribute__((always_inline)) inline array<float, 2> oksl_push_arr_weights(",
			"template<int N, typename T> __attribute__((always_inline)) inline T oksl_powi(",
			"__attribute__((always_inline)) inline float ok_helper_a(",
			"__attribute__((always_inline)) inline float4 ok_helper_b(",
			"__attribute__((always_inline)) inline void ok_main(",
			"fragment Oksl_Out oksl_main(",
		}) {
			testing.expectf(t, strings.contains(mf.msl, sub), "oplat frag missing %q:\n%s", sub, mf.msl)
		}
	}

	comp_src := `#version 310 es
layout(local_size_x = 1) in;
push P {
	layout(rgba8) writeonly image2D img;
	uint* rw;
} u;
void write_px(writeonly highp image2D im, ivec2 q, vec4 v) {
	imageStore(im, q, v);
}
void main() {
	uint prev = atomicCompSwap(u.rw[0], 0u, 1u);
	write_px(u.img, ivec2(0, 0), vec4(float(prev), 0.0, 0.0, 1.0));
}`
	mc, cerrs, cok := compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, cok, "oplat comp compile: %s", format_errors(cerrs, context.temp_allocator))
	defer destroy(mc)
	if cok {
		expect_spirv_v13(t, "always_inline_comp", mc.spirv)
		check_all_non_entry_always_inline(t, "oplat_comp", mc.msl)
		for sub in ([?]string{
			"template<typename T> __attribute__((always_inline)) inline void oksl_fence(",
			"template<typename P, typename T> __attribute__((always_inline)) inline T oksl_cas(",
			"template<access oksl_a0>\n__attribute__((always_inline)) inline void ok_write_px(",
			"__attribute__((always_inline)) inline void ok_main(",
			"kernel void oksl_main(",
		}) {
			testing.expectf(t, strings.contains(mc.msl, sub), "oplat comp missing %q:\n%s", sub, mc.msl)
		}
	}

	sdl_src := `#version 300 es
precision highp float;
uniform sampler2DArray tex;
layout(std430) readonly buffer B { vec4 data[]; } b;
in vec2 v_uv;
out vec4 o;
float helper_a(float x) {
	return pow(x, 3.0);
}
void main() {
	o = textureLod(tex, vec3(v_uv, 0.0), 0.0) + texelFetch(tex, ivec3(0, 0, 0), 0) + helper_a(b.data[0].x);
}`
	msdl, serrs, sok := compile(sdl_src, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu})
	testing.expectf(t, sok, "sdl_gpu compile: %s", format_errors(serrs, context.temp_allocator))
	defer destroy(msdl)
	if sok {
		testing.expect(t, !strings.contains(msdl.msl, "always_inline"), "SDL_GPU MSL must not emit always_inline")
	}

	// Recursion is rejected under Oplat as in all profiles, so always_inline can never hit a cycle.
	rec_cases := [?]string{
		`#version 300 es
		precision highp float;
		out vec4 o;
		float f(float x) { return x > 0.0 ? f(x - 1.0) : 1.0; }
		void main() { o = vec4(f(2.0)); }`,
		`#version 300 es
		precision highp float;
		out vec4 o;
		float g(float x);
		float f(float x) { return x > 0.0 ? g(x - 1.0) : 1.0; }
		float g(float x) { return f(x); }
		void main() { o = vec4(f(2.0)); }`,
	}
	for rsrc, ri in rec_cases {
		rm, rerrs, rok := compile(rsrc, {profile = .Glsl, stage = .Fragment, layout = .Oplat, no_spirv = true, no_msl = true, no_cpu = true})
		defer destroy(rm)
		testing.expectf(t, !rok, "recursion case %d must fail", ri)
		if !rok {
			has_rec := false
			for er in rerrs {
				if er.code == .Recursion {
					has_rec = true
					break
				}
			}
			testing.expectf(t, has_rec, "recursion case %d expected .Recursion, got %s", ri, format_errors(rerrs, context.temp_allocator))
		}
	}
}

@(test)
test_oplat_ptr_index_chains_and_inline :: proc(t: ^testing.T) {
	// Checks that .Oplat pointer subscripts inline pure single-return helpers
	// and split additive 32-bit offsets into OpPtrAccessChain (with ArrayStride,
	// no Int64 capability) in SPIR-V and 64-bit `long(int(...))` sums in MSL,
	// while preserving negative-int-converted-to-uint offsets and avoiding
	// duplication of non-pure/discarding arguments.
	src := `#version 300 es
precision highp float;
push P {
	readonly vec4* rows;
	readonly uint* buf;
	uint base;
	int neg_i;
	uint wrap_s;
	int discard_flag;
} u;
layout(location = 0) out vec4 o;

uint rd_word(uint i) { return u.buf[i]; }
float rd_f(uint i) { return uintBitsToFloat(rd_word(i)); }
vec2 rd_pt(uint c, vec2 rc) { return vec2(rd_f(c), rd_f(c + 1u)) - rc; }
vec4 Q(int i) { return u.rows[u.base + uint(i)]; }
uint idx_off(int k) { return uint(k); }
float discard_read(int i) {
	if (u.discard_flag != 0) discard;
	return u.rows[uint(i)].x;
}

void main() {
	uint s = u.wrap_s;
	uint off = uint(u.neg_i);
	vec4 r_direct = u.rows[u.base + uint(u.neg_i)];
	vec4 r_helper = Q(-2);
	vec4 r_var    = u.rows[u.base + off];
	vec4 r_sub    = u.rows[u.base - 1u];
	uint w_sub    = rd_word(s + 1u);
	vec2 p_dup    = rd_pt(u.base + 2u, vec2(0.0));
	vec2 p_nondup = rd_pt(rd_word(0u), vec2(0.0));
	vec4 r_fnidx  = u.rows[u.base + idx_off(-1)];
	float d_val   = discard_read(0);
	o = r_direct + r_helper + r_var + r_sub + r_fnidx + vec4(float(w_sub), p_dup.x + p_nondup.x, d_val, 1.0);
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, ok, "compile failed: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}

	expect_spirv_v13(t, "ptr_index_chains", m.spirv)
	// No Int64 capability (11); uses OpPtrAccessChain (67) and ArrayStride (6).
	testing.expect(t, !spirv_has_cap(m.spirv, 11), "SPIR-V must not declare Int64 capability")
	testing.expect(t, spirv_has_op(m.spirv, 67), "SPIR-V must emit OpPtrAccessChain")
	testing.expect(t, spirv_has_decor(m.spirv, 6), "SPIR-V must decorate strided pointer with ArrayStride")

	// Extract ok_main body in MSL to verify call sites were inlined cleanly
	// except multi-use memory-reading argument (rd_word(0u)) and discarding helper.
	main_pos := strings.index(m.msl, "void ok_main(")
	testing.expect(t, main_pos >= 0, "MSL missing ok_main")
	if main_pos >= 0 {
		main_body := m.msl[main_pos:]
		testing.expect(t, !strings.contains(main_body, "ok_Q("), "ok_Q must be inlined in ok_main")
		testing.expect(t, !strings.contains(main_body, "ok_rd_word("), "ok_rd_word must be inlined in ok_main")
		testing.expect(t, strings.contains(main_body, "ok_rd_pt("), "ok_rd_pt with non-duplicable arg rd_word(0u) must not duplicate memory load")
		testing.expect(t, strings.contains(main_body, "ok_discard_read("), "discarding helper must not be inlined")
		testing.expect(t, strings.contains(main_body, "long(int("), "MSL multi-term pointer indices must compute in signed 64-bit long(int(...))")
	}
}

@(test)
test_oplat_inlined_pointee_handles :: proc(t: ^testing.T) {
	// Checks that cloning pointer-handle expressions when inlining pure
	// helpers produces valid SPIR-V (OpPtrAccessChain / PhysicalStorageBuffer)
	// and complete MSL (`u.ok_block[...]`, never `u.ok_`), across repro,
	// bare texture2D*, texture2DArray, sampler/array, sampling builtins, and
	// mixed pointer-arithmetic helpers.
	repro_src := `#version 300 es
precision highp float;
precision highp int;
struct Blk { vec4 frame; texture2D maps[3]; };
push P { readonly Blk* block; };
layout(location = 0) out vec4 o;
vec4 at(ivec2 p) { return texelFetch(block[0].maps[2], p, 0); }
void main() { o = at(ivec2(gl_FragCoord.xy)); }`

	mr, rerrs, rok := compile(repro_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, rok, "repro compile failed: %s", format_errors(rerrs, context.temp_allocator))
	defer destroy(mr)
	if !rok {
		return
	}
	expect_spirv_v13(t, "inlined_pointee_handle_repro", mr.spirv)
	testing.expect(t, !spirv_has_cap(mr.spirv, 11), "repro SPIR-V must not declare Int64")
	testing.expect(t, !strings.contains(mr.msl, "u.ok_)"), "repro MSL must not emit unnamed u.ok_ handle")
	testing.expect(t, strings.contains(mr.msl, "u.ok_block[0u].ok_maps[2u]"), "repro MSL must read u.ok_block[0u].ok_maps[2u]")
	if mpos := strings.index(mr.msl, "void ok_main("); mpos >= 0 {
		mb := mr.msl[mpos:]
		testing.expect(t, !strings.contains(mb, "ok_at("), "ok_at must be inlined in ok_main")
		testing.expect(t, strings.contains(mb, "u.ok_block[0u].ok_maps[2u]"), "ok_main must contain inlined handle load")
	}

	full_src := `#version 300 es
precision highp float;
precision highp int;
struct TexBox { texture2D tex; };
struct Blk {
	vec4 frame;
	texture2D maps[3];
	texture2DArray arr_maps[2];
	sampler smp;
	sampler smps[2];
};
push P {
	readonly Blk* block;
	readonly TexBox* texs;
	readonly vec4* weights;
	uint base;
	int idx;
} u;
layout(location = 0) out vec4 o;

vec4 fetch_m(ivec2 p) { return texelFetch(u.block[0].maps[2], p, 0); }
vec4 fetch_box(ivec2 p) { return texelFetch(u.texs[0].tex, p, 0); }
vec4 fetch_arr(ivec3 p) { return texelFetch(u.block[0].arr_maps[1], p, 0); }
vec4 sample_lod_m(vec2 uv) { return textureLod(u.block[0].maps[1], u.block[0].smp, uv, 0.0); }
vec4 sample_grad_m(vec2 uv) { return textureGrad(u.block[0].maps[0], u.block[0].smps[1], uv, vec2(0.01, 0.0), vec2(0.0, 0.01)); }
vec4 sample_imp_m(vec2 uv) { return texture(u.block[0].maps[0], u.block[0].smps[0], uv); }
ivec2 sz_m() { return textureSize(u.block[0].maps[2], 0); }
vec4 forward_to_helper(texture2D tx, sampler sm, vec2 uv) {
	vec2 sz = vec2(textureSize(tx, 0));
	return texture(tx, sm, uv / max(sz, vec2(1.0)));
}
vec4 call_with_ptr_handle(vec2 uv) { return forward_to_helper(u.block[0].maps[1], u.block[0].smp, uv); }
vec4 weighted_fetch(ivec2 p, int off) {
	return texelFetch(u.block[0].maps[2], p, 0) * u.weights[u.base + uint(off)];
}

void main() {
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec2 uv = gl_FragCoord.xy * 0.01;
	o = fetch_m(p) + fetch_box(p) + fetch_arr(ivec3(p, 0)) +
		sample_lod_m(uv) + sample_grad_m(uv) + sample_imp_m(uv) +
		call_with_ptr_handle(uv) + weighted_fetch(p, u.idx) +
		vec4(vec2(sz_m()), 0.0, 1.0);
}`

	mf, ferrs, fok := compile(full_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expectf(t, fok, "full compile failed: %s", format_errors(ferrs, context.temp_allocator))
	defer destroy(mf)
	if !fok {
		return
	}
	expect_spirv_v13(t, "inlined_pointee_handle_full", mf.spirv)
	testing.expect(t, !spirv_has_cap(mf.spirv, 11), "full SPIR-V must not declare Int64")
	testing.expect(t, !strings.contains(mf.msl, "u.ok_)"), "full MSL must not emit unnamed u.ok_ handle")
	testing.expect(t, strings.contains(mf.msl, "u.ok_texs[0u].ok_tex"), "full MSL must read TexBox* u.ok_texs[0u].ok_tex")
	testing.expect(t, strings.contains(mf.msl, "u.ok_block[0u].ok_arr_maps[1u]"), "full MSL must read texture2DArray handle")
	testing.expect(t, strings.contains(mf.msl, "u.ok_block[0u].ok_smps[1u]"), "full MSL must read sampler array handle")
	testing.expect(t, strings.contains(mf.msl, "long(int("), "full MSL must preserve long(int(...)) in weighted_fetch")
}

@(test)
test_oplat_fixed_rule_bool_and_matrices :: proc(t: ^testing.T) {
	// 1. testdata/uniforms.glsl compiles unchanged under .Oplat and matches .Sdl_Gpu CPU output bit-for-bit.
	usrc, rerr := os.read_entire_file("testdata/uniforms.glsl", context.temp_allocator)
	testing.expectf(t, rerr == nil, "read testdata/uniforms.glsl: %v", rerr)
	if rerr == nil {
		mo, eo, oko := compile(string(usrc), {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
		defer destroy(mo)
		testing.expectf(t, oko, "uniforms.glsl under Oplat failed: %s", format_errors(eo, context.temp_allocator))
		ms, es, oks := compile(string(usrc), {profile = .Shadertoy, stage = .Fragment, layout = .Sdl_Gpu})
		defer destroy(ms)
		testing.expectf(t, oks, "uniforms.glsl under Sdl_Gpu failed: %s", format_errors(es, context.temp_allocator))
		if oko && oks {
			expect_spirv_v13(t, "uniforms_glsl_oplat", mo.spirv)
			testing.expect(t, strings.contains(mo.msl, "static_assert(sizeof(oksl_push_Oksl_Uniforms)"), "MSL must emit push record static_assert")
			W, H :: 16, 16
			ro_words := make([]u32, (mo.block_size + 3) / 4, context.temp_allocator)
			ro := slice.to_bytes(ro_words)[:mo.block_size]
			rs := make([]u8, ms.block_size, context.temp_allocator)
			po_words := make([]u32, (mo.push.size + 3) / 4, context.temp_allocator)
			po := slice.to_bytes(po_words)[:mo.push.size]
			scratch: Scratch
			defer scratch_destroy(&scratch)
			for inv in 0 ..< 2 {
				for &b in ro { b = 0 }
				for &b in rs { b = 0 }
				write_builtins(mo, ro, {resolution = {W, H, 1}})
				write_builtins(ms, rs, {resolution = {W, H, 1}})
				set_uniform(mo, ro, "uInvert", {f32(inv)})
				set_uniform(ms, rs, "uInvert", {f32(inv)})
				set_uniform(mo, ro, "uGain", {0.9})
				set_uniform(ms, rs, "uGain", {0.9})
				set_uniform(mo, ro, "uPick", {2})
				set_uniform(ms, rs, "uPick", {2})
				rot := [4]f32{0.8, 0.6, -0.6, 0.8}
				set_uniform(mo, ro, "uRot", rot[:])
				set_uniform(ms, rs, "uRot", rot[:])
				set_uniform(mo, ro, "uTint", {0.2, 0.5, 0.8}, 0)
				set_uniform(ms, rs, "uTint", {0.2, 0.5, 0.8}, 0)
				set_uniform(mo, ro, "uTint", {0.4, 0.7, 0.1}, 1)
				set_uniform(ms, rs, "uTint", {0.4, 0.7, 0.1}, 1)
				set_uniform(mo, ro, "uTint", {0.9, 0.3, 0.6}, 2)
				set_uniform(ms, rs, "uTint", {0.9, 0.3, 0.6}, 2)
				base := u64(0x2000)
				(^u64)(&po[0])^ = base
				out_oj := make([]u8, W * H * 4, context.temp_allocator)
				out_oi := make([]u8, W * H * 4, context.temp_allocator)
				out_sj := make([]u8, W * H * 4, context.temp_allocator)
				run(&mo.program, po, W, H, out_oj, W * 4, &scratch, {spans = {{base = base, bytes = ro}}})
				p_oi := mo.program
				p_oi.jit_body, p_oi.jit_init = nil, nil
				run(&p_oi, po, W, H, out_oi, W * 4, &scratch, {spans = {{base = base, bytes = ro}}})
				run(&ms.program, rs, W, H, out_sj, W * 4, &scratch)
				testing.expectf(t, slice.equal(out_oj, out_oi), "uniforms.glsl Oplat JIT vs interp mismatch (inv=%d)", inv)
				testing.expectf(t, slice.equal(out_oj, out_sj), "uniforms.glsl Oplat vs Sdl_Gpu mismatch (inv=%d)", inv)
			}
		}
	}

	// 2. All bool / bvec / mat2..4 + arrays (including dynamic indexing and non-0/1 raw b32 values).
	src := `#version 300 es
precision highp float;
precision highp int;
uniform bool u_flag;
uniform bvec2 u_b2;
uniform bvec3 u_b3;
uniform bvec4 u_b4;
uniform bool u_barr[3];
uniform bvec2 u_bv_arr[2];
uniform mat2 u_m2;
uniform mat3 u_m3;
uniform mat4 u_m4;
uniform mat2 u_m2_arr[2];
uniform mat3 u_m3_arr[2];
uniform mat4 u_m4_arr[2];
uniform int u_idx;
layout(location = 0) out vec4 o;
void main() {
	vec2 p = gl_FragCoord.xy * 0.05;
	mat2 m2a = u_m2_arr[u_idx] + u_m2_arr[1];
	mat3 m3a = u_m3_arr[u_idx] + u_m3_arr[0];
	mat4 m4a = u_m4_arr[u_idx];
	vec2 v2 = (u_m2 * m2a) * p;
	vec3 v3 = (u_m3 * m3a) * vec3(p, 1.0);
	vec4 v4 = (u_m4 * m4a) * vec4(p, 0.5, 1.0);
	bool b = (u_flag && !(!u_flag)) || u_barr[u_idx] || u_b2.x || u_b3.z || u_b4.w || u_bv_arr[u_idx].y;
	o = vec4(v2.x + v3.x, v2.y + v3.y, v3.z + v4.z, b ? clamp(v4.w, 0.1, 1.0) : 0.25);
}`
	mo, eo, oko := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(mo)
	testing.expectf(t, oko, "fixed-rule bool/mat compile failed: %s", format_errors(eo, context.temp_allocator))
	ms, es, oks := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(ms)
	testing.expectf(t, oks, "sdl bool/mat compile failed: %s", format_errors(es, context.temp_allocator))
	if oko && oks {
		expect_spirv_v13(t, "fixed_rule_bool_mat", mo.spirv)
		testing.expect(t, !strings.contains(mo.msl, "constant Oksl_Uniforms&"), "MSL must not emit SDL Oksl_Uniforms overload")
		testing.expect(t, strings.contains(mo.msl, "static_assert(__builtin_offsetof(oksl_push_Oksl_Uniforms, ok_u_m3)"), "MSL must check mat3 offset")

		Rec :: struct {
			u_flag:   b32,
			u_b2:     [2]b32,
			u_b3:     [3]b32,
			u_b4:     [4]b32,
			u_barr:   [3]b32,
			u_bv_arr: [2][2]b32,
			u_m2:     matrix[2, 2]f32,
			u_m3:     matrix[3, 3]f32,
			u_m4:     matrix[4, 4]f32,
			u_m2_arr: [2]matrix[2, 2]f32,
			u_m3_arr: [2]matrix[3, 3]f32,
			u_m4_arr: [2]matrix[4, 4]f32,
			u_idx:    i32,
		}
		testing.expect_value(t, mo.block_size, size_of(Rec))
		testing.expect_value(t, find_or_panic(mo, "u_m3").offset, int(offset_of(Rec, u_m3)))
		testing.expect_value(t, find_or_panic(mo, "u_m3_arr").stride, size_of(matrix[3, 3]f32))

		m2 := [4]f32{0.8, 0.2, -0.3, 0.9}
		m3 := [9]f32{0.5, 0.1, 0.0, -0.2, 0.6, 0.1, 0.1, -0.1, 0.7}
		m4 := [16]f32{1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0.1, 0.2, 0.3, 0.8}
		m2_1 := [4]f32{0.4, -0.1, 0.2, 0.5}
		m3_1 := [9]f32{0.9, 0, 0.1,  0.1, 0.8, 0,  0, 0.2, 0.6}
		m4_1 := [16]f32{0.9, 0, 0, 0,  0, 0.7, 0, 0,  0, 0, 0.5, 0,  0.2, 0.1, 0.4, 0.9}

		ro_words := make([]u32, (mo.block_size + 3) / 4, context.temp_allocator)
		ro := slice.to_bytes(ro_words)[:mo.block_size]
		rs := make([]u8, ms.block_size, context.temp_allocator)
		po_words := make([]u32, (mo.push.size + 3) / 4, context.temp_allocator)
		po := slice.to_bytes(po_words)[:mo.push.size]
		scratch: Scratch
		defer scratch_destroy(&scratch)
		for idx in 0 ..< 2 {
			for raw_flag in ([?]u32{0, 7}) {
				for &b in ro { b = 0 }
				for &b in rs { b = 0 }
				for tgt, bi in ([?]^Module{mo, ms}) {
					blk := ro if bi == 0 else rs
					set_uniform(tgt, blk, "u_b2", {0, 1})
					set_uniform(tgt, blk, "u_b3", {0, 1, f32(idx)})
					set_uniform(tgt, blk, "u_b4", {0, 0, 0, 0})
					set_uniform(tgt, blk, "u_barr", {f32(raw_flag != 0 ? 1 : 0)}, 0)
					set_uniform(tgt, blk, "u_barr", {0}, 1)
					set_uniform(tgt, blk, "u_bv_arr", {0, 1}, 1)
					set_uniform(tgt, blk, "u_m2", m2[:])
					set_uniform(tgt, blk, "u_m3", m3[:])
					set_uniform(tgt, blk, "u_m4", m4[:])
					set_uniform(tgt, blk, "u_m2_arr", m2[:], 0)
					set_uniform(tgt, blk, "u_m2_arr", m2_1[:], 1)
					set_uniform(tgt, blk, "u_m3_arr", m3[:], 0)
					set_uniform(tgt, blk, "u_m3_arr", m3_1[:], 1)
					set_uniform(tgt, blk, "u_m4_arr", m4[:], 0)
					set_uniform(tgt, blk, "u_m4_arr", m4_1[:], 1)
					set_uniform(tgt, blk, "u_idx", {f32(idx)})
					set_uniform(tgt, blk, "u_flag", {1 if raw_flag != 0 else 0})
				}
				// Inject raw non-0/1 bits (7) directly into Oplat record's u_flag to verify b32 normalization.
				(^u32)(&ro[0])^ = raw_flag
				W, H :: 8, 8
				base := u64(0x3000)
				(^u64)(&po[0])^ = base
				out_oj := make([][4]f32, W * H, context.temp_allocator)
				out_oi := make([][4]f32, W * H, context.temp_allocator)
				out_sj := make([][4]f32, W * H, context.temp_allocator)
				run_f32(&mo.program, po, W, H, out_oj, &scratch, {spans = {{base = base, bytes = ro}}})
				p_oi := mo.program
				p_oi.jit_body, p_oi.jit_init = nil, nil
				run_f32(&p_oi, po, W, H, out_oi, &scratch, {spans = {{base = base, bytes = ro}}})
				run_f32(&ms.program, rs, W, H, out_sj, &scratch)
				testing.expectf(t, slice.equal(out_oj, out_oi), "Oplat bool/mat JIT vs interp mismatch (idx=%d flag=%d)", idx, raw_flag)
				testing.expectf(t, slice.equal(out_oj, out_sj), "Oplat bool/mat vs Sdl_Gpu mismatch (idx=%d flag=%d)", idx, raw_flag)
			}
		}
	}

	// 3. Explicit push blocks still reject bool / bvec.
	mpb, perrs, pok := compile("#version 300 es\nprecision highp float;\npush P { bool b; } u;\nout vec4 c;\nvoid main() { c = vec4(u.b ? 1.0 : 0.0); }", {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	testing.expect(t, !pok && has_error_code(perrs, .Push_Bool), "explicit push bool must still fail with Push_Bool")
	destroy(mpb)

	find_or_panic :: proc(m: ^Module, name: string) -> Uniform_Info {
		u, _ := find_uniform(m, name)
		return u
	}
}

@(test)
test_oplat_fixed_push_helper :: proc(t: ^testing.T) {
	make_solid_tex :: proc(r, g, b, a: u8, filter: Channel_Filter, wrap: [2]Channel_Wrap) -> (img: Channel_Image, backing: []u8) {
		W, H :: 4, 4
		backing = make([]u8, W * H * 4, context.temp_allocator)
		for i := 0; i < len(backing); i += 4 {
			backing[i + 0] = r
			backing[i + 1] = g
			backing[i + 2] = b
			backing[i + 3] = a
		}
		img = Channel_Image{format = .Rgba8, pixels = backing, width = W, height = H, stride = W * 4, filter = filter, wrap = wrap}
		return
	}
	red, _ := make_solid_tex(240, 20, 10, 255, .Nearest, {.Clamp, .Clamp})
	green, _ := make_solid_tex(20, 220, 30, 255, .Nearest, {.Clamp, .Clamp})
	blue, _ := make_solid_tex(10, 40, 245, 255, .Linear, {.Repeat, .Repeat})
	scratch: Scratch
	defer scratch_destroy(&scratch)

	// 1. Sparse Shadertoy channel 1 only (`iChannel1` -> `textures[1]`).
	st1_src := `void mainImage(out vec4 c, in vec2 p) { c = texture(iChannel1, p / iResolution.xy); }`
	m1o, e1o, ok1o := compile(st1_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer destroy(m1o)
	m1s, e1s, ok1s := compile(st1_src, {profile = .Shadertoy, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(m1s)
	testing.expectf(t, ok1o && ok1s, "st1 compile: %s / %s", format_errors(e1o, context.temp_allocator), format_errors(e1s, context.temp_allocator))
	if ok1o && ok1s {
		testing.expect_value(t, m1o.channels_used, bit_set[0 ..< SAMPLER_COUNT]{1})
		W, H :: 4, 4
		ro_w := make([]u32, (m1o.block_size + 3) / 4, context.temp_allocator)
		ro := slice.to_bytes(ro_w)[:m1o.block_size]
		rs := make([]u8, m1s.block_size, context.temp_allocator)
		write_builtins(m1o, ro, {resolution = {W, H, 1}})
		write_builtins(m1s, rs, {resolution = {W, H, 1}})
		texs := [3]Channel_Image{red, green, blue}
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, m1o, ro, texs[:])
		out_o := make([]u8, W * H * 4, context.temp_allocator)
		out_s := make([]u8, W * H * 4, context.temp_allocator)
		run(&m1o.program, push, W, H, out_o, W * 4, &scratch, ropts)
		run(&m1s.program, rs, W, H, out_s, W * 4, &scratch, {channel_images = texs[:]})
		testing.expect(t, slice.equal(out_o, out_s), "sparse iChannel1 fixed_push vs Sdl_Gpu mismatch")
		testing.expect_value(t, out_o[1], u8(220))
	}

	// 2. Sparse Shadertoy channels 0 and 2 with distinct samplers + sub-region options preserved.
	st02_src := `uniform float uWeight;
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = p / iResolution.xy * 2.3;
	c = mix(texture(iChannel0, uv), texture(iChannel2, uv), uWeight);
}`
	m02o, _, ok02o := compile(st02_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer destroy(m02o)
	m02s, _, ok02s := compile(st02_src, {profile = .Shadertoy, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(m02s)
	testing.expect(t, ok02o && ok02s)
	if ok02o && ok02s {
		testing.expect_value(t, m02o.channels_used, bit_set[0 ..< SAMPLER_COUNT]{0, 2})
		grad_px := make([]u8, 4 * 4 * 4, context.temp_allocator)
		for y in 0 ..< 4 {
			for x in 0 ..< 4 {
				i := (y * 4 + x) * 4
				grad_px[i + 0], grad_px[i + 1], grad_px[i + 2], grad_px[i + 3] = u8(x * 60), u8(y * 60), 180, 255
			}
		}
		chan2 := Channel_Image{format = .Rgba8, pixels = grad_px, width = 4, height = 4, stride = 16, filter = .Linear, wrap = {.Repeat, .Repeat}}
		texs := [3]Channel_Image{red, green, chan2}
		W, H :: 8, 6
		ro_w := make([]u32, (m02o.block_size + 3) / 4, context.temp_allocator)
		ro := slice.to_bytes(ro_w)[:m02o.block_size]
		rs := make([]u8, m02s.block_size, context.temp_allocator)
		write_builtins(m02o, ro, {resolution = {W, H, 1}})
		write_builtins(m02s, rs, {resolution = {W, H, 1}})
		set_uniform(m02o, ro, "uWeight", {0.5})
		set_uniform(m02s, rs, "uWeight", {0.5})
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, m02o, ro, texs[:], {x = 2, y = 2, w = 4, h = 4})
		testing.expect_value(t, ropts.x, 2)
		testing.expect_value(t, ropts.w, 4)
		out_o := make([]u8, W * H * 4, context.temp_allocator)
		out_s := make([]u8, W * H * 4, context.temp_allocator)
		run(&m02o.program, push, W, H, out_o, W * 4, &scratch, ropts)
		run(&m02s.program, rs, W, H, out_s, W * 4, &scratch, {x = 2, y = 2, w = 4, h = 4, channel_images = texs[:]})
		testing.expect(t, slice.equal(out_o, out_s), "sparse iChannel0+iChannel2 fixed_push vs Sdl_Gpu mismatch")
	}

	// 3. SkSL with bool + mat2 + uniform shader child + run_f32.
	sk_src := `uniform shader child;
uniform bool uFlip;
uniform float2x2 uRot;
half4 main(float2 p) {
	float2 q = uRot * p;
	half4 s = child.eval(uFlip ? p : q);
	return half4(s.rgb, 1.0);
}`
	sko, _, oksko := compile(sk_src, {profile = .Sksl, stage = .Fragment, layout = .Oplat})
	defer destroy(sko)
	sks, _, oksks := compile(sk_src, {profile = .Sksl, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(sks)
	testing.expect(t, oksko && oksks)
	if oksko && oksks {
		W, H :: 4, 4
		ro_w := make([]u32, (sko.block_size + 3) / 4, context.temp_allocator)
		ro := slice.to_bytes(ro_w)[:sko.block_size]
		rs := make([]u8, sks.block_size, context.temp_allocator)
		write_builtins(sko, ro, {resolution = {W, H, 1}})
		write_builtins(sks, rs, {resolution = {W, H, 1}})
		set_uniform(sko, ro, "uFlip", {1})
		set_uniform(sks, rs, "uFlip", {1})
		rot := [4]f32{0, 1, -1, 0}
		set_uniform(sko, ro, "uRot", rot[:])
		set_uniform(sks, rs, "uRot", rot[:])
		texs := [1]Channel_Image{blue}
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, sko, ro, texs[:])
		out_o := make([][4]f32, W * H, context.temp_allocator)
		out_s := make([][4]f32, W * H, context.temp_allocator)
		run_f32(&sko.program, push, W, H, out_o, &scratch, ropts)
		run_f32(&sks.program, rs, W, H, out_s, &scratch, {channel_images = texs[:]})
		testing.expect(t, slice.equal(out_o, out_s), "SkSL fixed_push run_f32 mismatch")
	}

	// 4. GLSL sampler-only (nil uniforms), uniform-only (nil textures), and empty shader (`m.push.size == 0`).
	sampler_only, _, okso := compile("#version 300 es\nprecision highp float;\nuniform sampler2D tex;\nlayout(location=0) in vec2 uv;\nlayout(location=0) out vec4 c;\nvoid main() { c = texture(tex, uv); }", {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(sampler_only)
	testing.expect(t, okso && sampler_only.block_size == 0)
	if okso {
		texs := [1]Channel_Image{green}
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, sampler_only, nil, texs[:])
		testing.expect_value(t, len(ropts.spans), 0)
		out := make([]u8, 4 * 4 * 4, context.temp_allocator)
		run(&sampler_only.program, push, 4, 4, out, 16, &scratch, ropts)
		testing.expect_value(t, out[1], u8(220))
	}

	empty_m, _, okem := compile("#version 300 es\nprecision highp float;\nlayout(location=0) out vec4 c;\nvoid main() { c = vec4(0.5, 0.0, 0.0, 1.0); }", {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(empty_m)
	testing.expect(t, okem && empty_m.push.size == 0)
	if okem {
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, empty_m, nil, nil, {x = 1, y = 1, w = 2, h = 2})
		testing.expect(t, push == nil)
		testing.expect_value(t, ropts.x, 1)
		out := make([]u8, 4 * 4 * 4, context.temp_allocator)
		run(&empty_m.program, push, 4, 4, out, 16, &scratch, ropts)
		testing.expect_value(t, out[(1 * 4 + 1) * 4 + 0], u8(128))
	}

	// Verify `oplat_sampler_index` encodes filter + wrap bits identically to `OPLAT_SAMPLERS`.
	for idx in 0 ..< len(OPLAT_SAMPLERS) {
		s := OPLAT_SAMPLERS[idx]
		testing.expect_value(t, oplat_sampler_index(s.filter, s.wrap), u32(idx))
	}

	// 5. Sparse GLSL channels: channel 1 alone (`t1` -> `textures[1]`).
	glsl1_src := `#version 300 es
precision highp float;
uniform sampler2D t0;
uniform sampler2D t1;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 c;
void main() { c = texture(t1, uv); }`
	g1o, _, okg1o := compile(glsl1_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(g1o)
	g1s, _, okg1s := compile(glsl1_src, {profile = .Glsl, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(g1s)
	testing.expect(t, okg1o && okg1s)
	if okg1o && okg1s {
		// GLSL assigns declared samplers densely from 0; leave textures[0] unbound to verify channel 1 uses textures[1].
		testing.expect_value(t, g1o.channels_used, bit_set[0 ..< SAMPLER_COUNT]{0, 1})
		W, H :: 4, 4
		texs := [3]Channel_Image{{}, green, blue}
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, g1o, nil, texs[:])
		out_o := make([]u8, W * H * 4, context.temp_allocator)
		out_s := make([]u8, W * H * 4, context.temp_allocator)
		run(&g1o.program, push, W, H, out_o, W * 4, &scratch, ropts)
		run(&g1s.program, nil, W, H, out_s, W * 4, &scratch, {channel_images = texs[:]})
		testing.expect(t, slice.equal(out_o, out_s), "sparse GLSL channel 1 fixed_push vs Sdl_Gpu mismatch")
		testing.expect_value(t, out_o[1], u8(220))
	}

	// 6. Sparse SkSL channels: channels 0 and 2 (`c0` -> `textures[0]`, `c2` -> `textures[2]`) with distinct samplers.
	sk02_src := `uniform shader c0;
uniform shader c1;
uniform shader c2;
half4 main(float2 p) {
	return mix(c0.eval(p * 2.3), c2.eval(p * 2.3), half(0.5));
}`
	sk02o, _, oksk02o := compile(sk02_src, {profile = .Sksl, stage = .Fragment, layout = .Oplat})
	defer destroy(sk02o)
	sk02s, _, oksk02s := compile(sk02_src, {profile = .Sksl, stage = .Fragment, layout = .Sdl_Gpu})
	defer destroy(sk02s)
	testing.expect(t, oksk02o && oksk02s)
	if oksk02o && oksk02s {
		// SkSL assigns declared children densely from 0; leave textures[1] unbound to verify channels 0 and 2 use textures[0] and textures[2].
		testing.expect_value(t, sk02o.channels_used, bit_set[0 ..< SAMPLER_COUNT]{0, 1, 2})
		grad_px := make([]u8, 4 * 4 * 4, context.temp_allocator)
		for y in 0 ..< 4 {
			for x in 0 ..< 4 {
				i := (y * 4 + x) * 4
				grad_px[i + 0], grad_px[i + 1], grad_px[i + 2], grad_px[i + 3] = u8(x * 60), u8(y * 60), 180, 255
			}
		}
		chan2 := Channel_Image{format = .Rgba8, pixels = grad_px, width = 4, height = 4, stride = 16, filter = .Linear, wrap = {.Repeat, .Repeat}}
		texs := [3]Channel_Image{red, {}, chan2}
		W, H :: 6, 6
		ro_w := make([]u32, (sk02o.block_size + 3) / 4, context.temp_allocator)
		ro := slice.to_bytes(ro_w)[:sk02o.block_size]
		rs := make([]u8, sk02s.block_size, context.temp_allocator)
		write_builtins(sk02o, ro, {resolution = {W, H, 1}})
		write_builtins(sk02s, rs, {resolution = {W, H, 1}})
		fp: Fixed_Push
		push, ropts := fixed_push(&fp, sk02o, ro, texs[:])
		out_o := make([][4]f32, W * H, context.temp_allocator)
		out_s := make([][4]f32, W * H, context.temp_allocator)
		run_f32(&sk02o.program, push, W, H, out_o, &scratch, ropts)
		run_f32(&sk02s.program, rs, W, H, out_s, &scratch, {channel_images = texs[:]})
		testing.expect(t, slice.equal(out_o, out_s), "sparse SkSL channels 0+2 fixed_push vs Sdl_Gpu mismatch")
	}
}

@(test)
test_oplat_texture_sizes_from_textures :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
push P {
	texture2D tex;
	sampler smp;
} u;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 c;
void main() {
	ivec2 s0 = textureSize(u.tex, 0);
	ivec2 s1 = textureSize(u.tex, 1);
	vec4 f1_in = texelFetch(u.tex, ivec2(1, 1), 1);
	vec4 f1_out = texelFetch(u.tex, ivec2(5, 1), 1);
	vec4 samp = texture(u.tex, u.smp, uv * 2.0);
	c = vec4(float(s0.x * 100 + s0.y), float(s1.x * 100 + s1.y), f1_in.r + f1_out.r * 10.0, samp.g);
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed: %s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}

	TW, TH :: 8, 4
	lvl0 := make([]u8, TW * TH * 4, context.temp_allocator)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			lvl0[i + 0], lvl0[i + 1], lvl0[i + 2], lvl0[i + 3] = 51, u8(25 + (x + y) * 15), 0, 255
		}
	}
	lvl_bytes := channel_levels_bytes(.Rgba8, 4, TW, TH, 2, 1)
	backing := make([]u8, lvl_bytes, context.temp_allocator)
	levels: [1]Channel_Level
	channel_levels_layout(levels[:], backing, .Rgba8, 4, TW, TH, 1)
	lvl1 := make([]u8, 4 * 2 * 4, context.temp_allocator)
	for i := 0; i < len(lvl1); i += 4 {
		lvl1[i + 0], lvl1[i + 1], lvl1[i + 2], lvl1[i + 3] = 204, 102, 0, 255
	}
	copy(levels[0].texels, lvl1)

	tex2 := Channel_Image{
		format = .Rgba8,
		pixels = lvl0,
		width  = TW,
		height = TH,
		stride = TW * 4,
		levels = levels[:],
	}
	dummy_px := [4]u8{10, 20, 30, 255}
	dummy := Channel_Image{format = .Rgba8, pixels = dummy_px[:], width = 1, height = 1, stride = 4}

	// Handle 2 lives at textures[2], whereas the shader has only one oplat channel (index 0).
	// Intentionally pass conflicting channel_sizes/channel_levels to confirm .Oplat ignores them.
	Push_Data :: struct { tex, smp: u32 }
	pd := Push_Data{tex = 2, smp = 0}
	W, H :: 4, 4
	out_j_nil := make([][4]f32, W * H, context.temp_allocator)
	out_j_bogus := make([][4]f32, W * H, context.temp_allocator)
	out_i_nil := make([][4]f32, W * H, context.temp_allocator)
	out_i_bogus := make([][4]f32, W * H, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)

	texs := [3]Channel_Image{dummy, dummy, tex2}
	bad_sizes := [1][3]i32{{99, 77, 5}}
	bad_levels := [1]i32{1}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	run_f32(&m.program, slice.bytes_from_ptr(&pd, size_of(pd)), W, H, out_j_nil, &scratch, {
		textures = texs[:],
		samplers = OPLAT_SAMPLERS[:],
	})
	run_f32(&m.program, slice.bytes_from_ptr(&pd, size_of(pd)), W, H, out_j_bogus, &scratch, {
		textures       = texs[:],
		samplers       = OPLAT_SAMPLERS[:],
		channel_sizes  = bad_sizes[:],
		channel_levels = bad_levels[:],
	})
	run_f32(&p_int, slice.bytes_from_ptr(&pd, size_of(pd)), W, H, out_i_nil, &scratch, {
		textures = texs[:],
		samplers = OPLAT_SAMPLERS[:],
	})
	run_f32(&p_int, slice.bytes_from_ptr(&pd, size_of(pd)), W, H, out_i_bogus, &scratch, {
		textures       = texs[:],
		samplers       = OPLAT_SAMPLERS[:],
		channel_sizes  = bad_sizes[:],
		channel_levels = bad_levels[:],
	})

	testing.expect(t, slice.equal(out_j_nil, out_j_bogus), "Oplat JIT must ignore Run_Options.channel_sizes/channel_levels")
	testing.expect(t, slice.equal(out_i_nil, out_i_bogus), "Oplat interp must ignore Run_Options.channel_sizes/channel_levels")
	testing.expect(t, slice.equal(out_j_nil, out_i_nil), "Oplat JIT vs interp textureSize mismatch")
	testing.expect_value(t, out_j_nil[0][0], f32(804))
	testing.expect_value(t, out_j_nil[0][1], f32(402))
	testing.expect(t, math.abs(out_j_nil[0][2] - f32(204)/f32(255)) < 1e-5, "texelFetch level 1 should read textures[2] level 1 (204/255) and ignore channel_levels")
}

@(test)
test_oplat_null_and_misaligned_handle_ptr :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
struct Box { texture2D tex; };
push P { readonly Box* box; } u;
layout(location = 0) out vec4 c;
void main() { c = texelFetch(u.box[0].tex, ivec2(0), 0); }`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed: %s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}

	red_px := [4]u8{240, 20, 10, 255}
	green_px := [4]u8{20, 220, 30, 255}
	texs := [2]Channel_Image{
		{format = .Rgba8, pixels = red_px[:], width = 1, height = 1, stride = 4},
		{format = .Rgba8, pixels = green_px[:], width = 1, height = 1, stride = 4},
	}
	h_green := u32(1)
	h_bytes := slice.bytes_from_ptr(&h_green, size_of(h_green))
	spans := [2]Gpu_Span{
		{base = 0, bytes = h_bytes},
		{base = 0x1000, bytes = h_bytes},
	}
	scratch: Scratch
	defer scratch_destroy(&scratch)
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil
	out_j := make([]u8, 4, context.temp_allocator)
	out_i := make([]u8, 4, context.temp_allocator)

	for tc in ([?]struct {
		ptr:    u64,
		want_r: u8,
		want_g: u8,
	}{
		{ptr = 0, want_r = 240, want_g = 20},
		{ptr = 0x1002, want_r = 240, want_g = 20},
		{ptr = 0x1000, want_r = 20, want_g = 220},
	}) {
		ptr := tc.ptr
		push := slice.bytes_from_ptr(&ptr, size_of(ptr))
		run(&m.program, push, 1, 1, out_j, 4, &scratch, {spans = spans[:], textures = texs[:], samplers = OPLAT_SAMPLERS[:]})
		run(&p_int, push, 1, 1, out_i, 4, &scratch, {spans = spans[:], textures = texs[:], samplers = OPLAT_SAMPLERS[:]})
		testing.expect(t, slice.equal(out_j, out_i), "null/misaligned handle ptr JIT vs interp mismatch")
		testing.expect_value(t, out_j[0], tc.want_r)
		testing.expect_value(t, out_j[1], tc.want_g)
	}
}

@(test)
test_oplat_storage_rgba16f :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 4, local_size_y = 2) in;
push P {
	layout(rgba16f) writeonly image2D dst_wo;
	layout(rgba16f) image2D dst_rw;
	ivec2* sizes;
} p;
void main() {
	ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
	if (xy.x == 0 && xy.y == 0) {
		p.sizes[0] = imageSize(p.dst_wo);
		p.sizes[1] = imageSize(p.dst_rw);
	}
	ivec2 sz = imageSize(p.dst_rw);
	if (xy.x < sz.x && xy.y < sz.y) {
		vec4 prev = imageLoad(p.dst_rw, xy);
		vec4 next = prev * 2.0 + vec4(float(xy.x) * 0.5, -float(xy.y) * 1.25, 42.5, -0.5);
		imageStore(p.dst_rw, xy, next);
		imageStore(p.dst_wo, xy, next + vec4(1.0));
	}
	// Out-of-bounds read returns 0 and write is dropped.
	vec4 oob = imageLoad(p.dst_rw, ivec2(-1, sz.y));
	imageStore(p.dst_wo, ivec2(sz.x, 0), vec4(99.0));
	if (xy.x == 0 && xy.y == 0) {
		p.sizes[2] = ivec2(int(oob.x * 100.0 + oob.w * 100.0), 7);
	}
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok, "rgba16f compile: %s", format_errors(errs, context.temp_allocator))
	defer destroy(m)
	if !ok {
		return
	}
	expect_spirv_v13(t, "oplat_storage_rgba16f", m.spirv)
	testing.expect(t, strings.contains(m.msl, "img2d_w"), "expected img2d_w in MSL")
	testing.expect(t, strings.contains(m.msl, "img2d_rw"), "expected img2d_rw in MSL")
	testing.expect(t, !strings.contains(m.msl, "oksl_fence(texture2d_array"), "unexpected texture2d_array fence in 2D shader")

	Spv_Binding1_Var :: struct {
		spv_fmt:      u32,
		non_readable: bool,
	}
	collect_binding1_vars :: proc(spv: []u32, allocator := context.temp_allocator) -> []Spv_Binding1_Var {
		Var_Entry :: struct {
			id, ptr_type: u32,
		}
		img_fmt := make(map[u32]u32, context.temp_allocator)
		arr_elem := make(map[u32]u32, context.temp_allocator)
		ptr_elem := make(map[u32]u32, context.temp_allocator)
		has_set0 := make(map[u32]bool, context.temp_allocator)
		has_bind1 := make(map[u32]bool, context.temp_allocator)
		non_read := make(map[u32]bool, context.temp_allocator)
		vars := make([dynamic]Var_Entry, context.temp_allocator)
		for idx := 5; idx < len(spv); {
			wc := int(spv[idx] >> 16)
			op := Op(spv[idx] & 0xffff)
			if wc <= 0 || idx + wc > len(spv) {
				break
			}
			#partial switch op {
			case .Decorate:
				if wc >= 3 {
					target, dec := spv[idx + 1], spv[idx + 2]
					if dec == DEC_DESCRIPTOR_SET && wc >= 4 && spv[idx + 3] == 0 {
						has_set0[target] = true
					} else if dec == DEC_BINDING && wc >= 4 && spv[idx + 3] == 1 {
						has_bind1[target] = true
					} else if dec == DEC_NON_READABLE {
						non_read[target] = true
					}
				}
			case .Type_Image:
				if wc >= 9 {
					img_fmt[spv[idx + 1]] = spv[idx + 8]
				}
			case .Type_Runtime_Array:
				if wc >= 3 {
					arr_elem[spv[idx + 1]] = spv[idx + 2]
				}
			case .Type_Pointer:
				if wc >= 4 {
					ptr_elem[spv[idx + 1]] = spv[idx + 3]
				}
			case .Variable:
				if wc >= 4 && spv[idx + 3] == SC_UNIFORM_CONSTANT {
					append(&vars, Var_Entry{id = spv[idx + 2], ptr_type = spv[idx + 1]})
				}
			}
			idx += wc
		}
		out := make([dynamic]Spv_Binding1_Var, allocator)
		for v in vars {
			if has_set0[v.id] && has_bind1[v.id] {
				append(&out, Spv_Binding1_Var{
					spv_fmt      = img_fmt[arr_elem[ptr_elem[v.ptr_type]]],
					non_readable = non_read[v.id],
				})
			}
		}
		return out[:]
	}

	// Verify set 0 binding 1 declares two Rgba16f (format 2) OpTypeImage aliases: writeonly (NonReadable) and read-write.
	vars_m := collect_binding1_vars(m.spirv)
	testing.expect_value(t, len(vars_m), 2)
	saw_wo16, saw_rw16 := false, false
	for v in vars_m {
		testing.expect_value(t, v.spv_fmt, u32(2))
		if v.non_readable {
			saw_wo16 = true
		} else {
			saw_rw16 = true
		}
	}
	testing.expect(t, saw_wo16 && saw_rw16, "expected both NonReadable and read-write Rgba16f binding-1 variables")
	W, H :: 4, 2
	Push_Data :: struct {
		dst_wo, dst_rw: u32,
		sizes:          u64,
	}
	pd := Push_Data{dst_wo = 0, dst_rw = 1, sizes = 0x2000}
	push_bytes := slice.bytes_from_ptr(&pd, size_of(pd))

	init_half := proc(vals: []f32, allocator := context.temp_allocator) -> []u8 {
		u16s := make([]u16, len(vals), allocator)
		for v, i in vals {
			u16s[i] = f32_to_f16(v)
		}
		return slice.to_bytes(u16s)
	}
	read_half4 :: proc(data: []u8, stride, x, y: int) -> [4]f32 {
		rs := stride if stride != 0 else 4 * 8
		off := y * rs + x * 8
		out: [4]f32
		for c in 0 ..< 4 {
			hv := u16(data[off + c * 2]) | (u16(data[off + c * 2 + 1]) << 8)
			out[c] = f16_to_f32(hv)
		}
		return out
	}

	rw_init := make([]f32, W * H * 4, context.temp_allocator)
	for i in 0 ..< W * H {
		rw_init[i * 4 + 0] = -1.25 + f32(i) * 0.25
		rw_init[i * 4 + 1] = 3.5
		rw_init[i * 4 + 2] = -0.5
		rw_init[i * 4 + 3] = 1.0
	}

	wo_j := make([]u32, (W * H * 8) / 4, context.temp_allocator)
	wo_i := make([]u32, (W * H * 8) / 4, context.temp_allocator)
	rw_j := init_half(rw_init)
	rw_i := init_half(rw_init)
	sizes_j := make([][2]i32, 3, context.temp_allocator)
	sizes_i := make([][2]i32, 3, context.temp_allocator)

	scratch: Scratch
	defer scratch_destroy(&scratch)
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	run_compute(&m.program, push_bytes, {1, 1, 1}, &scratch, {
		spans  = {{base = pd.sizes, bytes = slice.to_bytes(sizes_j)}},
		images = {
			0 = {data = slice.to_bytes(wo_j), width = W, height = H, format = .Rgba16f},
			1 = {data = rw_j, width = W, height = H, format = .Rgba16f},
		},
	})
	run_compute(&p_int, push_bytes, {1, 1, 1}, &scratch, {
		spans  = {{base = pd.sizes, bytes = slice.to_bytes(sizes_i)}},
		images = {
			0 = {data = slice.to_bytes(wo_i), width = W, height = H, format = .Rgba16f},
			1 = {data = rw_i, width = W, height = H, format = .Rgba16f},
		},
	})

	testing.expect(t, slice.equal(wo_j, wo_i), "rgba16f wo JIT != interp")
	testing.expect(t, slice.equal(rw_j, rw_i), "rgba16f rw JIT != interp")
	testing.expect(t, slice.equal(sizes_j, sizes_i), "rgba16f sizes JIT != interp")
	testing.expect_value(t, sizes_j[0], [2]i32{W, H})
	testing.expect_value(t, sizes_j[1], [2]i32{W, H})
	testing.expect_value(t, sizes_j[2], [2]i32{0, 7})

	for y in 0 ..< H {
		for x in 0 ..< W {
			idx := y * W + x
			p0 := [4]f32{rw_init[idx * 4 + 0], rw_init[idx * 4 + 1], rw_init[idx * 4 + 2], rw_init[idx * 4 + 3]}
			want_rw := [4]f32{
				p0[0] * 2 + f32(x) * 0.5,
				p0[1] * 2 - f32(y) * 1.25,
				p0[2] * 2 + 42.5,
				p0[3] * 2 - 0.5,
			}
			got_rw := read_half4(rw_j, W * 8, x, y)
			got_wo := read_half4(slice.to_bytes(wo_j), W * 8, x, y)
			for c in 0 ..< 4 {
				testing.expectf(t, got_rw[c] == want_rw[c], "(%d,%d)[%d] rw=%v want=%v", x, y, c, got_rw[c], want_rw[c])
				testing.expectf(t, got_wo[c] == want_rw[c] + 1, "(%d,%d)[%d] wo=%v want=%v", x, y, c, got_wo[c], want_rw[c] + 1)
			}
		}
	}

	// Helper parameter format propagation with rgba16f, conflict rejection, and rgba8-only SPIR-V isolation.
	helper_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba16f) writeonly image2D dst; } p;
void write_texel(writeonly image2D im, ivec2 xy, vec4 v) { imageStore(im, xy, v); }
void main() { write_texel(p.dst, ivec2(0), vec4(-1.5, 2.25, 0.5, 1.0)); }`
	mh, herrs, hok := compile(helper_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, hok, "rgba16f helper compile: %s", format_errors(herrs, context.temp_allocator))
	defer destroy(mh)
	if hok {
		expect_spirv_v13(t, "oplat_storage_rgba16f_helper", mh.spirv)
		vars_h := collect_binding1_vars(mh.spirv)
		testing.expect_value(t, len(vars_h), 1)
		if len(vars_h) == 1 {
			testing.expect_value(t, vars_h[0], Spv_Binding1_Var{spv_fmt = 2, non_readable = true})
		}
		buf_j := make([]u32, 2, context.temp_allocator)
		buf_i := make([]u32, 2, context.temp_allocator)
		p_hi := mh.program
		p_hi.jit_body, p_hi.jit_init = nil, nil
		hz := u32(0)
		run_compute(&mh.program, slice.bytes_from_ptr(&hz, size_of(hz)), {1, 1, 1}, &scratch, {
			images = {{data = slice.to_bytes(buf_j), width = 1, height = 1, format = .Rgba16f}},
		})
		run_compute(&p_hi, slice.bytes_from_ptr(&hz, size_of(hz)), {1, 1, 1}, &scratch, {
			images = {{data = slice.to_bytes(buf_i), width = 1, height = 1, format = .Rgba16f}},
		})
		testing.expect(t, slice.equal(buf_j, buf_i), "rgba16f helper JIT != interp")
		got := read_half4(slice.to_bytes(buf_j), 8, 0, 0)
		testing.expectf(t, got == [4]f32{-1.5, 2.25, 0.5, 1.0}, "helper wrote %v", got)
	}

	conflict_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) writeonly image2D d8; layout(rgba16f) writeonly image2D d16; } p;
void write_texel(writeonly image2D im, ivec2 xy, vec4 v) { imageStore(im, xy, v); }
void main() { write_texel(p.d8, ivec2(0), vec4(1.0)); write_texel(p.d16, ivec2(0), vec4(1.0)); }`
	mc, cerrs, cok := compile(conflict_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, !cok && has_error_code(cerrs, .Image_Param_Format), "mixed format helper should fail with Image_Param_Format: %s", format_errors(cerrs, context.temp_allocator))
	destroy(mc)

	// An rgba8-only module creates only the rgba8 SPIR-V table (Rgba16f format id 2 never appears in OpTypeImage).
	r8_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) writeonly image2D dst; } p;
void main() { imageStore(p.dst, ivec2(0), vec4(1.0)); }`
	m8, _, ok8 := compile(r8_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer destroy(m8)
	testing.expect(t, ok8, "rgba8-only compile")
	if ok8 {
		vars_8 := collect_binding1_vars(m8.spirv)
		testing.expect_value(t, len(vars_8), 1)
		if len(vars_8) == 1 {
			testing.expect_value(t, vars_8[0], Spv_Binding1_Var{spv_fmt = 4, non_readable = true})
		}
	}

	// Dual dst8/dst16 module passes spirv-val and declares one Rgba8 and one Rgba16f binding-1 variable.
	dual_src := `#version 310 es
layout(local_size_x = 1) in;
push P {
	layout(rgba8) writeonly image2D dst8;
	layout(rgba16f) writeonly image2D dst16;
	uint mode;
} p;
void main() {
	ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
	if (p.mode == 0u) {
		imageStore(p.dst8, xy, vec4(0.5, 0.25, 0.75, 1.0));
	} else {
		imageStore(p.dst16, xy, vec4(-2.0, 4.5, 0.25, 1.0));
	}
}`
	md, errs_d, ok_d := compile(dual_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok_d, "dual compile: %s", format_errors(errs_d, context.temp_allocator))
	defer destroy(md)
	if !ok_d {
		return
	}
	expect_spirv_v13(t, "oplat_storage_dual_mismatch", md.spirv)
	vars_d := collect_binding1_vars(md.spirv)
	testing.expect_value(t, len(vars_d), 2)
	saw_d8, saw_d16 := false, false
	for v in vars_d {
		testing.expect(t, v.non_readable, "dual binding-1 aliases should be NonReadable")
		if v.spv_fmt == 4 {
			saw_d8 = true
		} else if v.spv_fmt == 2 {
			saw_d16 = true
		}
	}
	testing.expect(t, saw_d8 && saw_d16, "dual shader must declare both Rgba8 and Rgba16f binding-1 aliases")
	Dual_Push :: struct {
		dst8, dst16, mode: u32,
	}
	p_dual_i := md.program
	p_dual_i.jit_body, p_dual_i.jit_init = nil, nil

	buf8_j := make([]u32, 4, context.temp_allocator)
	buf8_i := make([]u32, 4, context.temp_allocator)
	pd0 := Dual_Push{dst8 = 0, dst16 = 0, mode = 0}
	run_compute(&md.program, slice.bytes_from_ptr(&pd0, size_of(pd0)), {2, 2, 1}, &scratch, {
		images = {{data = slice.to_bytes(buf8_j), width = 2, height = 2, format = .Rgba8}},
	})
	run_compute(&p_dual_i, slice.bytes_from_ptr(&pd0, size_of(pd0)), {2, 2, 1}, &scratch, {
		images = {{data = slice.to_bytes(buf8_i), width = 2, height = 2, format = .Rgba8}},
	})
	testing.expect(t, slice.equal(buf8_j, buf8_i), "dual mode 0 JIT != interp")
	testing.expect_value(t, buf8_j[0], u32(0xFFBF_4080))

	buf16_j := make([]u32, 8, context.temp_allocator)
	buf16_i := make([]u32, 8, context.temp_allocator)
	pd1 := Dual_Push{dst8 = 0, dst16 = 0, mode = 1}
	run_compute(&md.program, slice.bytes_from_ptr(&pd1, size_of(pd1)), {2, 2, 1}, &scratch, {
		images = {{data = slice.to_bytes(buf16_j), width = 2, height = 2, format = .Rgba16f}},
	})
	run_compute(&p_dual_i, slice.bytes_from_ptr(&pd1, size_of(pd1)), {2, 2, 1}, &scratch, {
		images = {{data = slice.to_bytes(buf16_i), width = 2, height = 2, format = .Rgba16f}},
	})
	testing.expect(t, slice.equal(buf16_j, buf16_i), "dual mode 1 JIT != interp")
	for y in 0 ..< 2 {
		for x in 0 ..< 2 {
			got := read_half4(slice.to_bytes(buf16_j), 16, x, y)
			testing.expect_value(t, got, [4]f32{-2.0, 4.5, 0.25, 1.0})
		}
	}

	// Active access to format-mismatched 2D slots reads (0,0,0,0), drops writes, and gives size (0,0).
	active_src := `#version 310 es
layout(local_size_x = 1) in;
push P {
	layout(rgba8) image2D im8;
	layout(rgba16f) image2D im16;
	ivec4* out_vals;
} p;
void main() {
	ivec2 s8 = imageSize(p.im8);
	ivec2 s16 = imageSize(p.im16);
	vec4 r8 = imageLoad(p.im8, ivec2(0));
	vec4 r16 = imageLoad(p.im16, ivec2(0));
	imageStore(p.im8, ivec2(0), vec4(1.0));
	imageStore(p.im16, ivec2(0), vec4(2.0));
	p.out_vals[0] = ivec4(s8, int(dot(r8, vec4(1.0)) * 100.0), 11);
	p.out_vals[1] = ivec4(s16, int(dot(r16, vec4(1.0)) * 100.0), 22);
}`
	ma, errs_a, ok_a := compile(active_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	testing.expectf(t, ok_a, "active mismatch compile: %s", format_errors(errs_a, context.temp_allocator))
	defer destroy(ma)
	if !ok_a {
		return
	}
	Active_Push :: struct {
		im8, im16: u32,
		out_vals:  u64,
	}
	// Slot 0 holds rgba16f (mismatch on im8); slot 1 holds rgba8 (mismatch on im16).
	img16 := make([]u32, 8, context.temp_allocator)
	slice.fill(img16, u32(0x3C00_3C00))
	img8 := make([]u32, 4, context.temp_allocator)
	slice.fill(img8, u32(0x5566_7788))

	ap := Active_Push{im8 = 0, im16 = 1, out_vals = 0x3000}
	out_j := make([][4]i32, 2, context.temp_allocator)
	out_i := make([][4]i32, 2, context.temp_allocator)
	p_act_i := ma.program
	p_act_i.jit_body, p_act_i.jit_init = nil, nil

	run_compute(&ma.program, slice.bytes_from_ptr(&ap, size_of(ap)), {1, 1, 1}, &scratch, {
		spans  = {{base = ap.out_vals, bytes = slice.to_bytes(out_j)}},
		images = {
			0 = {data = slice.to_bytes(img16), width = 2, height = 2, format = .Rgba16f},
			1 = {data = slice.to_bytes(img8), width = 2, height = 2, format = .Rgba8},
		},
	})
	run_compute(&p_act_i, slice.bytes_from_ptr(&ap, size_of(ap)), {1, 1, 1}, &scratch, {
		spans  = {{base = ap.out_vals, bytes = slice.to_bytes(out_i)}},
		images = {
			0 = {data = slice.to_bytes(img16), width = 2, height = 2, format = .Rgba16f},
			1 = {data = slice.to_bytes(img8), width = 2, height = 2, format = .Rgba8},
		},
	})
	testing.expect(t, slice.equal(out_j, out_i), "active mismatch JIT != interp")
	testing.expect_value(t, out_j[0], [4]i32{0, 0, 0, 11})
	testing.expect_value(t, out_j[1], [4]i32{0, 0, 0, 22})
	// Writes were dropped; backing buffers untouched.
	testing.expect_value(t, img16[0], u32(0x3C00_3C00))
	testing.expect_value(t, img8[0], u32(0x5566_7788))
}

@(test)
test_oplat_inline_dead_code_independent :: proc(t: ^testing.T) {
	ctor_head := `#version 310 es
precision highp float;
push P {
	readonly uint* words;
} p;
uint word(uint i) { return p.words[i]; }
float wf(uint i) { return uintBitsToFloat(word(i)); }
vec2 pair(uint c, vec2 rc) {
	vec2 q = vec2(wf(c), wf(c + 1u)) - rc;
	return q;
}
`
	ctor_tail := `
layout(location = 0) out vec4 color;
void main() {
	vec2 v = pair(0u, vec2(0.5));
	color = vec4(v, 0.0, 1.0);
}
`
	user_head := `#version 310 es
precision highp float;
push P {
	readonly uint* words;
} p;
uint word(uint i) { return p.words[i]; }
float wf(uint i) { return uintBitsToFloat(word(i)); }
float combine(float a, float b) { return a + b; }
`
	user_tail := `
layout(location = 0) out vec4 color;
void main() {
	float v = combine(wf(0u), wf(1u));
	color = vec4(v, 0.0, 0.0, 1.0);
}
`
	build_src :: proc(head, tail: string, dead_stmts: int) -> string {
		b := strings.builder_make(context.temp_allocator)
		strings.write_string(&b, head)
		if dead_stmts >= 0 {
			strings.write_string(&b, "float dead_pad(float x) {\n")
			for _ in 0 ..< dead_stmts {
				strings.write_string(&b, "\tx = x + 1.0;\n")
			}
			strings.write_string(&b, "\treturn x;\n}\n")
		}
		strings.write_string(&b, tail)
		return strings.to_string(b)
	}

	Case :: struct {
		name, head, tail: string,
	}
	cases := [?]Case{
		{"ctor_arg", ctor_head, ctor_tail},
		{"user_arg", user_head, user_tail},
	}
	for cs in cases {
		base_src := build_src(cs.head, cs.tail, -1)
		bm, berrs, bok := compile(base_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat, no_cpu = true})
		testing.expectf(t, bok, "%s base compile: %s", cs.name, format_errors(berrs, context.temp_allocator))
		if !bok {
			destroy(bm)
			continue
		}
		base_spv := slice.clone(bm.spirv, context.temp_allocator)
		base_msl := strings.clone(bm.msl, context.temp_allocator)
		destroy(bm)
		// Only ok_wf's own definition appears; zero call sites remain.
		testing.expectf(t, strings.count(base_msl, "ok_wf(") == 1, "%s base kept un-inlined ok_wf call:\n%s", cs.name, base_msl)

		for k in 0 ..= 128 {
			src := build_src(cs.head, cs.tail, k)
			m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, layout = .Oplat, no_cpu = true})
			testing.expectf(t, ok, "%s k=%d compile: %s", cs.name, k, format_errors(errs, context.temp_allocator))
			if ok {
				spv_eq := slice.equal(m.spirv, base_spv)
				msl_eq := m.msl == base_msl
				testing.expectf(t, spv_eq, "%s k=%d SPIR-V changed with unreachable dead_pad", cs.name, k)
				testing.expectf(t, msl_eq, "%s k=%d MSL changed with unreachable dead_pad", cs.name, k)
				testing.expectf(t, strings.count(m.msl, "ok_wf(") == 1, "%s k=%d kept un-inlined ok_wf call", cs.name, k)
				if !spv_eq || !msl_eq {
					destroy(m)
					break
				}
			}
			destroy(m)
		}
	}
}
