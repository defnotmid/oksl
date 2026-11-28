package oksl

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:testing"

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
			"matrix array",
			`#version 300 es
precision highp float;
push P { mat2 m[2]; } u;
out vec4 c; void main() { c = vec4(u.m[0][0], 0.0, 1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Matrix_Array, false,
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
			.Push_Unsupported_Field, false,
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
			"dxbc requested with Oplat",
			`#version 300 es
precision highp float;
push P { float x; } u;
out vec4 c; void main() { c = vec4(u.x); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat, dxbc = true},
			.Oplat_Dxbc, false,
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
		name:     string,
		src:      string,
		want_sz:  int,
		want_al:  int,
		want_off: int,
	}
	cases := [?]Layout_Case{
		{
			"after_float",
			`#version 300 es
precision highp float;
push PtrAfterFloat { float f; readonly float* p; } u;
out vec4 c; void main() { c = vec4(u.f + u.p[0]); }`,
			size_of(PtrAfterFloat), align_of(PtrAfterFloat), int(offset_of(PtrAfterFloat, p)),
		},
		{
			"after_vec3",
			`#version 300 es
precision highp float;
push PtrAfterVec3 { vec3 v; readonly vec2* p; } u;
out vec4 c; void main() { c = vec4(u.v, u.p[0].x); }`,
			size_of(PtrAfterVec3), align_of(PtrAfterVec3), int(offset_of(PtrAfterVec3, p)),
		},
		{
			"after_mat4",
			`#version 300 es
precision highp float;
push PtrAfterMat4 { mat4 m; readonly float* p; } u;
out vec4 c; void main() { c = u.m[0] * u.p[0]; }`,
			size_of(PtrAfterMat4), align_of(PtrAfterMat4), int(offset_of(PtrAfterMat4, p)),
		},
		{
			"tail_pad",
			`#version 300 es
precision highp float;
push PtrTailPad { readonly float* p; float f; } u;
out vec4 c; void main() { c = vec4(u.p[0], u.f, 0.0, 1.0); }`,
			size_of(PtrTailPad), align_of(PtrTailPad), int(offset_of(PtrTailPad, p)),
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
			testing.expect(t, strings.contains(m.msl, "const device uint* ok_p;"), lc.name)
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

		// MSL must declare const device uint* and use Odin stride (20/4 = 5u) and field offset (12/4 = 3u).
		testing.expectf(t, strings.contains(ms.msl, "const device uint* ok_verts;"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "uint b = i * 5u;"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "as_type<float>(w[b + 3u])"), "%s", ms.msl)
		testing.expectf(t, strings.contains(ms.msl, "__builtin_offsetof(ok_P, ok_verts) == 64"), "%s", ms.msl)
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
			"readonly ptr to mat4",
			`#version 300 es
precision highp float;
push P { readonly mat4* p; } u;
out vec4 c; void main() { c = vec4(1.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Pointer_Element,
		},
		{
			"readonly ptr to struct with matrix",
			`#version 300 es
precision highp float;
struct S { vec3 a; mat2 m; };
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
			"fixed rule matrix uniform",
			`uniform float4x4 uXform;
half4 main(float2 p) { return (uXform * float4(p, 0.0, 1.0)).xyzw; }`,
			{profile = .Sksl, stage = .Fragment, layout = .Oplat},
			.Oplat_Record_Type,
		},
		{
			"fixed rule bool uniform",
			`#version 300 es
precision highp float;
uniform bool uFlag;
out vec4 c; void main() { c = vec4(uFlag ? 1.0 : 0.0); }`,
			{profile = .Glsl, stage = .Fragment, layout = .Oplat},
			.Push_Bool,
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
			testing.expect(t, strings.contains(m_op.msl, "u.ok_u["), m_op.msl)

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
			"struct_texture_handle",
			`#version 300 es
			precision highp float;
			struct S { texture2D t; };
			layout(location = 0) out vec4 c;
			void main() { c = vec4(0.0); }`,
			.Glsl, .Fragment, .Struct_Sampler,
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
			.Glsl, .Fragment, .Push_Unsupported_Field,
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
