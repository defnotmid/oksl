package oksl

import "base:intrinsics"
import "core:fmt"
import "core:log"
import "core:math"
import "core:mem"
import "core:mem/virtual"
import "core:os"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:testing"

// ---- helpers ------------------------------------------------------------------------

@(private = "file")
errors_of :: proc(src: string) -> string {
	m, errs, ok := compile(src)
	defer destroy(m)
	if ok {
		return ""
	}
	return strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
}

@(private = "file")
alloc_block :: proc(n: int, allocator := context.temp_allocator) -> []u8 {
	return slice.to_bytes(make([]u32, max((n + 3) / 4, 1), allocator))[:max(n, 0)]
}

// Runs `body` (statements that set `fragColor`, Shadertoy style with
// `fragCoord` growing upwards) in an SkSL main for one pixel of a 4x2 layer
// and returns pixel (x, y)'s colour.
@(private = "file")
eval_at :: proc(t: ^testing.T, body: string, x := 0, y := 0, prelude := "", loc := #caller_location) -> [4]f32 {
	src := fmt.tprintf(
		"uniform float3 iResolution;\nuniform float iTime;\n%s\nhalf4 main(float2 coord) {{\nfloat2 fragCoord = float2(coord.x, iResolution.y - coord.y);\nfloat4 fragColor = float4(0.0);\n%s\nreturn fragColor;\n}}\n",
		prelude,
		body,
	)
	m, errs, ok := compile(src)
	defer destroy(m)
	if !ok {
		testing.expectf(t, false, "compile failed:\n%s", format_errors(errs, context.temp_allocator), loc = loc)
		return {}
	}
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}, time = 2})
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out)
	return out[y * 4 + x]
}

@(private = "file")
eval :: proc(t: ^testing.T, body: string, prelude := "", loc := #caller_location) -> [4]f32 {
	return eval_at(t, body, prelude = prelude, loc = loc)
}

// Working memory for one run, freed with the temp allocator.
@(private = "file")
temp_scratch :: proc() -> ^Scratch {
	return new_clone(Scratch{make([dynamic]Reg, context.temp_allocator), make([dynamic]Lane_Mask, context.temp_allocator), make([dynamic]u32, context.temp_allocator), make([dynamic]Chan_Img, context.temp_allocator), make([dynamic][]u32, context.temp_allocator), make([dynamic]Channel_Image, context.temp_allocator), make([dynamic]Storage_Image, context.temp_allocator), make([dynamic]Jit_Buf, context.temp_allocator)}, context.temp_allocator)
}

@(private = "file")
near :: proc(t: ^testing.T, got, want: [4]f32, eps: f32 = 1e-5, loc := #caller_location) {
	for i in 0 ..< 4 {
		if !(abs(got[i] - want[i]) <= eps) {
			testing.expectf(t, false, "got %v, want %v", got, want, loc = loc)
			return
		}
	}
}

// ---- the preprocessor ---------------------------------------------------------------

// The preprocessed token texts of `src` (GLSL), space-separated, and the
// formatted errors.
@(private = "file")
pp_text :: proc(src: string) -> (text: string, errs: string) {
	errors := make([dynamic]Error, context.temp_allocator)
	toks := tokenize(src, context.temp_allocator)
	out := preprocess(toks[:], .Shadertoy, &errors, context.temp_allocator)
	b := strings.builder_make(context.temp_allocator)
	for tk, i in out {
		if tk.kind == .EOF {
			break
		}
		if i > 0 {
			strings.write_byte(&b, ' ')
		}
		strings.write_string(&b, tk.text)
	}
	return strings.to_string(b), format_errors(errors[:], context.temp_allocator)
}

@(test)
test_preprocessor_macros :: proc(t: ^testing.T) {
	expect_pp :: proc(t: ^testing.T, src, want: string, loc := #caller_location) {
		got, errs := pp_text(src)
		testing.expectf(t, got == want && errs == "", "%q:\ngot  %q\nwant %q\n%s", src, got, want, errs, loc = loc)
	}
	// Object-like, using earlier ones, never inside number suffixes.
	expect_pp(t, "#define PI 3.14\n#define TAU (2.0 * PI) // a turn\nfloat a = TAU + PI2;", "float a = ( 2.0 * 3.14 ) + PI2 ;")
	expect_pp(t, "#define e 2.0\nfloat c = 1e5 + e;", "float c = 1e5 + 2.0 ;")
	// Function-like: arguments are expanded first, parentheses nest, and a
	// name without '(' stays a name.
	expect_pp(t, "#define SQ(x) ((x)*(x))\nfloat b = SQ(f(1, 2));", "float b = ( ( f ( 1 , 2 ) ) * ( f ( 1 , 2 ) ) ) ;")
	expect_pp(t, "#define ADD(a, b) a + b\n#define ONE 1\nint i = ADD(ONE, ADD(2, 3));", "int i = 1 + 2 + 3 ;")
	expect_pp(t, "#define F(x) x\nint F = F(4);", "int F = 4 ;")
	expect_pp(t, "#define F (x)\nF", "( x )")
	expect_pp(t, "#define NONE() 7\nint n = NONE();", "int n = 7 ;")
	// Arguments across lines; a macro producing a macro call.
	expect_pp(t, "#define R(a) rot(a)\n#define G R\nG(\n  1.0);", "rot ( 1.0 ) ;")
	// A macro is not expanded inside itself.
	expect_pp(t, "#define x x + 1\nx;", "x + 1 ;")
	expect_pp(t, "#define f(a) a * f(a)\nf(2);", "2 * f ( 2 ) ;")
	// Continued lines and CRLF.
	expect_pp(t, "#define LONG(a) a + \\\r\n  1\r\nint l = LONG(2);", "int l = 2 + 1 ;")
	// Pasting, #undef.
	expect_pp(t, "#define CAT(a, b) a ## b\nfloat CAT(my, Var) = CAT(1, 0);", "float myVar = 10 ;")
	expect_pp(t, "#define A 1\n#undef A\nA", "A")
	// Ignored directives and the predefined macros.
	expect_pp(t, "#version 300 es\n#extension GL_OES_standard_derivatives : enable\n#pragma optimize(on)\nint v = __VERSION__ + GL_ES;", "int v = 300 + 1 ;")
}

@(test)
test_preprocessor_conditionals :: proc(t: ^testing.T) {
	expect_pp :: proc(t: ^testing.T, src, want: string, loc := #caller_location) {
		got, errs := pp_text(src)
		testing.expectf(t, got == want && errs == "", "%q:\ngot  %q\nwant %q\n%s", src, got, want, errs, loc = loc)
	}
	expect_pp(t, "#define Q 2\n#if Q == 1\na\n#elif Q == 2\nb\n#else\nc\n#endif", "b")
	expect_pp(t, "#ifdef NOPE\na\n#else\nb\n#endif\n#ifndef NOPE\nc\n#endif", "b c")
	expect_pp(t, "#define A\n#if defined(A) && !defined B\nyes\n#endif", "yes")
	expect_pp(t, "#if (1 + 2) * 3 == 9 && (7 % 4) == 3 && (1 << 3) == 8 && -1 < 0 && (0 ? 0 : 5) == 5\nok\n#endif", "ok")
	// Nested: the inner #if of a skipped branch is not evaluated.
	expect_pp(t, "#if 0\n#if UNDEFINED_NAME\nx\n#endif\n#elif 1\ny\n#endif", "y")
	expect_pp(t, "#define F(x) (x * 2)\n#if F(3) > 5\nbig\n#endif", "big")
	expect_pp(t, "#if HW_PERFORMANCE == 1\nfast\n#endif", "fast")
	// Errors: positions are the directive's.
	expect_err :: proc(t: ^testing.T, src, want: string, loc := #caller_location) {
		_, errs := pp_text(src)
		testing.expectf(t, strings.contains(errs, want), "%q: got %q, want %q", src, errs, want, loc = loc)
	}
	expect_err(t, "a\n#if 1\nb", "2:1: #if without #endif")
	expect_err(t, "#endif", "1:1: #endif without #if")
	expect_err(t, "#if 1\n#else\n#else\n#endif", "3:1: #else after #else")
	expect_err(t, "#if FOO\n#endif", "1:5: \"FOO\" is not a macro")
	expect_err(t, "#if 1 / 0\n#endif", "division by zero in #if")
	expect_err(t, "#if 1 +\n#endif", "1:1: #if expression ends early")
	expect_err(t, "#define SQ(x) x*x\nSQ(1, 2)", "2:1: macro SQ takes 1 arguments, got 2")
	expect_err(t, "#define SQ(x) x*x\nSQ(1", "2:1: unterminated argument list for macro SQ")
	expect_err(t, "#error stop here", "1:1: #error stop here")
	expect_err(t, "#frobnicate", "1:1: unknown directive #frobnicate")
	// #line renumbers the following lines.
	_, errs := pp_text("#line 100\n#if 1\n")
	testing.expectf(t, strings.contains(errs, "100:1: #if without #endif"), "%q", errs)
}

// ---- Shadertoy (the GLSL dialect) ---------------------------------------------------

// Builds a .F32 Channel_Image whose texels encode {(x+0.5)/w, (y+0.5)/h, level, ch}
// so sampled outputs can verify texture coordinates, mip levels and channel index.
@(private = "file")
make_uv_channel :: proc(w, h, ch: int, mip_count := 1, filter := Channel_Filter.Linear, allocator := context.temp_allocator) -> Channel_Image {
	fill_level :: proc(lw, lh, level, ch: int, allocator: mem.Allocator) -> []f32 {
		px := make([]f32, lw * lh * 4, allocator)
		for y in 0 ..< lh {
			for x in 0 ..< lw {
				i := (y * lw + x) * 4
				px[i + 0] = (f32(x) + 0.5) / f32(lw)
				px[i + 1] = (f32(y) + 0.5) / f32(lh)
				px[i + 2] = f32(level)
				px[i + 3] = f32(ch)
			}
		}
		return px
	}
	img := Channel_Image {
		format     = .F32,
		data       = fill_level(w, h, 0, ch, allocator),
		width      = w,
		height     = h,
		components = 4,
		filter     = filter,
	}
	if mip_count > 1 {
		mips := make([]Channel_Level, mip_count - 1, allocator)
		for l in 1 ..< mip_count {
			lw := max(w >> uint(l), 1)
			lh := max(h >> uint(l), 1)
			mips[l - 1] = {
				texels = slice.to_bytes(fill_level(lw, lh, l, ch, allocator)),
				width  = lw,
				height = lh,
			}
		}
		img.levels = mips
	}
	return img
}

@(private = "file")
uv_channels_from_sizes :: proc(sizes: [][3]i32, mip_count := 1, m: ^Module = nil) -> []Channel_Image {
	if len(sizes) > 0 {
		ch := make([]Channel_Image, len(sizes), context.temp_allocator)
		for s, i in sizes {
			if s.x > 0 && s.y > 0 {
				ch[i] = make_uv_channel(int(s.x), int(s.y), i, mip_count)
			}
		}
		return ch
	}
	if m != nil && m.num_samplers > 0 {
		ch := make([]Channel_Image, m.num_samplers, context.temp_allocator)
		for i in 0 ..< m.num_samplers {
			if i in m.channels_used {
				ch[i] = make_uv_channel(4, 2, i, mip_count)
			}
		}
		return ch
	}
	return nil
}

@(private = "file")
span_of :: proc(s: []$T) -> (ptr: u64, sp: Gpu_Span) {
	b := slice.to_bytes(s)
	p := u64(uintptr(raw_data(b)))
	return p, Gpu_Span{base = p, bytes = b}
}

@(private = "file")
run_fixed :: proc(m: ^Module, uniforms: []u8, w, h: int, rgba8: []u8, stride: int, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run(&m.program, push, w, h, rgba8, stride, temp_scratch(), ro)
}

@(private = "file")
run_f32_fixed :: proc(m: ^Module, uniforms: []u8, w, h: int, out: [][4]f32, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_f32(&m.program, push, w, h, out, temp_scratch(), ro)
}

@(private = "file")
run_targets_fixed :: proc(m: ^Module, uniforms: []u8, w, h: int, targets: [][][4]f32, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_targets(&m.program, push, w, h, targets, temp_scratch(), ro)
}

@(private = "file")
run_fragment_fixed :: proc(m: ^Module, uniforms: []u8, quads: Fragment_Quads, targets: [][][4]f32, shaded: []Quad_Lanes, scratch: ^Scratch, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_fragment(&m.program, push, quads, targets, shaded, scratch, ro)
}

@(private = "file")
run_vertex_fixed :: proc(m: ^Module, uniforms: []u8, count: int, positions: [][4]f32, varyings: []f32, scratch: ^Scratch, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_vertex(&m.program, push, count, positions, varyings, scratch, ro)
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
set_push_raw :: proc(m: ^Module, push: []u8, name: string, val: $T) -> bool {
	f, ok := find_push_field(m, name)
	if !ok || size_of(T) > f.size {
		return false
	}
	v := val
	mem.copy(&push[f.offset], &v, size_of(T))
	return true
}

// Compiles `src` as Shadertoy code and runs it on a 4x2 layer; channels
// report the uv sampled (and mip level / channel index in z / w).
@(private = "file")
run_shadertoy :: proc(t: ^testing.T, src: string, b: Builtins = {resolution = {4, 2, 1}}, sizes: [][3]i32 = nil, loc := #caller_location) -> (out: [][4]f32, m: ^Module) {
	errs: []Error
	ok: bool
	m, errs, ok = compile_shadertoy(src)
	if !ok {
		testing.expectf(t, false, "compile failed:\n%s", format_errors(errs, context.temp_allocator), loc = loc)
		destroy(m)
		return nil, nil
	}
	block := alloc_block(m.block_size)
	write_builtins(block, b)
	out = make([][4]f32, 8, context.temp_allocator)
	for &px in out {
		px = {-1, -1, -1, -1}
	}
	textures := uv_channels_from_sizes(sizes, mip_count = 3, m = m)
	run_f32_fixed(m, block, 4, 2, out, textures)
	return out, m
}

@(test)
test_shadertoy_entry :: proc(t: ^testing.T) {
	// Origin bottom-left, colour clamped, alpha 1; macros and precision.
	out, m := run_shadertoy(t, "precision highp float;\n#define K 0.5\n#define SCALE(v) ((v) * K)\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(SCALE(p.y), -1.0, 2.0, 0.0); }")
	if m != nil {
		near(t, out[0], {0.75, 0, 1, 1}) // top row: fragCoord.y = 1.5
		near(t, out[4], {0.25, 0, 1, 1})
		destroy(m)
	}
	// gl_FragCoord is fragCoord; the inputs come from the table.
	src := `
void mainImage(out vec4 c, in vec2 p) {
    c = vec4(gl_FragCoord.xy - p, iChannelTime[2] * 0.25, iSampleRate / 48000.0);
}`
	out, m = run_shadertoy(t, src, {resolution = {4, 2, 1}, sample_rate = 24000, channel_time = {0, 0, 2, 0}})
	if m != nil {
		near(t, out[5], {0, 0, 0.5, 1})
		testing.expect(t, m.inputs_used >= {.Channel_Time, .Sample_Rate, .Resolution})
		destroy(m)
	}
	// Declaring an input again, as code for other hosts does, is allowed.
	out, m = run_shadertoy(t, "uniform vec3 iResolution;\nuniform float iTime;\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(p / iResolution.xy, 0.0, 1.0); }")
	if m != nil {
		near(t, out[1], {0.375, 0.75, 0, 1})
		destroy(m)
	}
}

@(test)
test_shadertoy_texture :: proc(t: ^testing.T) {
	// texture() takes Shadertoy's uv (origin bottom-left); the sampler sees
	// the top-left uv of the same point.
	src := `
vec4 tap(sampler2D s, vec2 uv) { return texture(s, uv); }
void mainImage(out vec4 c, in vec2 p) {
    vec2 uv = p / iResolution.xy;
    vec4 a = texture(iChannel1, uv);
    vec4 b = textureLod(iChannel1, uv, 2.0);
    vec4 d = tap(iChannel1, uv);
    ivec2 size = textureSize(iChannel1, 0);
    vec4 f = texelFetch(iChannel1, ivec2(1, 0), 0);
    c = vec4(a.xy, b.z, 1.0);
    if (p.x > 3.0) c = vec4(d.xy, float(size.x * 100 + size.y), 1.0);
    if (p.x < 1.0 && p.y < 1.0) c = vec4(f.xy, 0.0, 1.0);
}`
	sizes := [][3]i32{{}, {8, 4, 1}}
	out, m := run_shadertoy(t, src, {resolution = {4, 2, 1}, channel_resolution = {{}, {8, 4, 1}, {}, {}}}, sizes)
	if m != nil {
		testing.expect_value(t, m.num_samplers, 2)
		testing.expect_value(t, m.channel_names[1], "iChannel1")
		testing.expect(t, .Channel1 in m.inputs_used && 0 not_in m.channels_used)
		// Pixel (1, 0): fragCoord (1.5, 1.5), uv (0.375, 0.75) -> top-left (0.375, 0.25).
		near(t, out[1], {0.375, 0.25, 1, 1})
		// Pixel (3, 0) through a sampler parameter; textureSize is 8x4.
		near(t, out[3], {0.875, 0.25, 1, 1})
		testing.expect(t, abs(out[7][2] - 1) < 1e-6) // 804 clamped to 1
		// Pixel (0, 1): texel (1, 0) of 8x4 counts from the bottom.
		near(t, out[4], {1.5 / 8, 1 - 0.5 / 4, 0, 1})
		destroy(m)
	}
	// A `uniform sampler2D` takes a channel the source doesn't name.
	out, m = run_shadertoy(t, "uniform sampler2D tex;\nvoid mainImage(out vec4 c, in vec2 p) { c = texture(tex, vec2(0.0)) + texture(iChannel0, vec2(0.0)); }")
	if m != nil {
		testing.expect_value(t, m.channel_names[0], "iChannel0")
		testing.expect_value(t, m.channel_names[1], "tex")
		destroy(m)
	}
}

@(test)
test_program :: proc(t: ^testing.T) {
	// Common's macros, structs and functions reach every pass; a buffer
	// reads itself and a later buffer as the previous frame, an earlier one
	// as this frame's; buffers keep their raw colour.
	desc := Program_Desc {
		common = `
#define GAIN 2.0
struct Cell { float v; };
float shade(Cell c) { return c.v * GAIN; }`,
		sources = #partial {
			.Buffer_A = `
#define LOCAL 1.0
void mainImage(out vec4 c, in vec2 p) {
    Cell cell = Cell(1.5);
    c = vec4(shade(cell), -LOCAL, 0.0, 0.25) + 0.0 * (texture(iChannel0, vec2(0.0)) + texture(iChannel1, vec2(0.0)));
}`,
			.Buffer_B = "void mainImage(out vec4 c, in vec2 p) { c = texture(iChannel0, p / iResolution.xy) * GAIN; }",
			.Image = "void mainImage(out vec4 c, in vec2 p) { c = vec4(shade(Cell(4.0))) + texture(iChannel0, vec2(0.0)) + texture(iChannel3, vec2(0.0)); }",
		},
	}
	desc.channels[.Buffer_A] = {{.Buffer, u8(Pass_Kind.Buffer_A)}, {.Buffer, u8(Pass_Kind.Buffer_B)}, {}, {}}
	desc.channels[.Buffer_B] = {{.Buffer, u8(Pass_Kind.Buffer_A)}, {.External, 9}, {}, {}}
	desc.channels[.Image] = {{.Buffer, u8(Pass_Kind.Buffer_B)}, {}, {}, {.External, 7}}
	g, errs, ok := compile_program(desc)
	defer destroy_program(g)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(g.passes), 3)
	testing.expect_value(t, g.passes[2].kind, Pass_Kind.Image)
	testing.expect_value(t, g.index[.Buffer_C], -1)
	want := []Edge{{0, 0, .Previous, 0}, {0, 1, .Previous, 1}, {1, 0, .Buffer, 0}, {2, 0, .Buffer, 1}, {2, 3, .External, 7}}
	testing.expect_value(t, len(g.edges), len(want))
	for e, i in want {
		if i < len(g.edges) {
			testing.expect_value(t, g.edges[i], e)
		}
	}
	testing.expect_value(t, g.passes[1].edges, Range{2, 1})
	block := alloc_block(1024)
	write_builtins(block, {resolution = {4, 2, 1}})
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(g.passes[0].module, block, 4, 2, out)
	near(t, out[0], {3, -1, 0, 0.25})
	run_f32_fixed(g.passes[2].module, block, 4, 2, out)
	near(t, out[0], {1, 1, 1, 1})

	program_errors :: proc(desc: Program_Desc) -> string {
		g, errs, ok := compile_program(desc)
		defer destroy_program(g)
		return "" if ok else strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
	}
	// A pass's macros stay in it; errors name their source; Common's are
	// reported once; a channel bound to a missing buffer points at its use.
	bad := Program_Desc {
		common = "float twice(float x) { return x * missing; }",
		sources = #partial {
			.Buffer_A = "#define K 1.0\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(K); }",
			.Image = "void mainImage(out vec4 c, in vec2 p) {\n    c = vec4(K) + texture(iChannel2, p);\n}",
		},
	}
	bad.channels[.Image][2] = {.Buffer, u8(Pass_Kind.Buffer_C)}
	text := program_errors(bad)
	testing.expectf(t, strings.count(text, "Common:1:35: undeclared identifier \"missing\"") == 1, "got:\n%s", text)
	testing.expectf(t, strings.contains(text, "Image:2:14: undeclared identifier \"K\""), "got:\n%s", text)
	bad.common = ""
	bad.sources[.Image] = "void mainImage(out vec4 c, in vec2 p) {\n    c = texture(iChannel2, p);\n}"
	testing.expect_value(t, program_errors(bad), "Image:2:17: iChannel2 reads Buffer C, which the program does not have\n")
	bad.sources[.Image] = ""
	testing.expect_value(t, program_errors(bad), "Image:1:1: a program needs an Image pass\n")
}

@(test)
test_switch :: proc(t: ^testing.T) {
	body := `
int mode = int(fragCoord.x);
float r = 0.0;
switch (mode) {
case 0:
    r += 1.0;
case 1:
    r += 10.0;
    break;
case 2: {
    r = 100.0;
    break;
}
case 3:
default:
    float k = 7.0;
    for (int i = 0; i < 3; i++) {
        if (i == 1) continue;
        r += k;
    }
}
uint u = 2u;
switch (u) { case 1u: r = -1.0; break; case 2u: r += 0.5; }
fragColor = vec4(r);
`
	near(t, eval_at(t, body, 0, 0), {11.5, 11.5, 11.5, 11.5})
	near(t, eval_at(t, body, 1, 0), {10.5, 10.5, 10.5, 10.5})
	near(t, eval_at(t, body, 2, 0), {100.5, 100.5, 100.5, 100.5})
	near(t, eval_at(t, body, 3, 0), {14.5, 14.5, 14.5, 14.5})
	// The same in Shadertoy code, with a return inside a case.
	src := `
float pick(int m) {
    switch (m) {
    case 0: return 0.25;
    case 1:
    case 2: return 0.5;
    }
    return 1.0;
}
void mainImage(out vec4 c, in vec2 p) { c = vec4(pick(int(p.x)), 0.0, 0.0, 1.0); }`
	out, m := run_shadertoy(t, src)
	if m != nil {
		testing.expect(t, out[0][0] == 0.25 && out[1][0] == 0.5 && out[2][0] == 0.5 && out[3][0] == 1)
		testing.expect(t, strings.contains(m.msl, "switch (") && strings.contains(m.msl, "case 1:"))
		destroy(m)
	}
	// Cases no lane reaches do not run: their texture reads call no sampler.
	{
		dm, errs, ok := compile_shadertoy(`
void mainImage(out vec4 c, in vec2 p) {
    c = vec4(0.25);
    switch (int(iTime)) {
    case 0:
        c = texture(iChannel0, p / iResolution.xy);
        break;
    case 2:
        c = vec4(0.5);
        break;
    default:
        c = texelFetch(iChannel0, ivec2(0), 0);
    }
}`)
		defer destroy(dm)
		testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
		if ok {
			block := alloc_block(dm.block_size)
			write_builtins(block, {resolution = {4, 2, 1}, time = 2})
			px := make([][4]f32, 8, context.temp_allocator)
			run_f32_fixed(dm, block, 4, 2, px, {make_uv_channel(4, 2, 0)})
			testing.expectf(t, px[0] == {0.5, 0.5, 0.5, 1}, "got %v", px[0])
		}
	}
	cases := [?][2]string {
		{"half4 main(float2 p) {\n  switch (p.x) { case 1: break; }\n  return half4(1);\n}", "2:13: switch needs an int or uint, not float"},
		{"half4 main(float2 p) {\n  int k = int(p.x);\n  switch (1) { case k: break; }\n  return half4(1);\n}", "3:21: case label must be a constant integer expression"},
		{"half4 main(float2 p) {\n  switch (1) { case 1: case 1: break; }\n  return half4(1);\n}", "2:24: case 1 is already handled"},
		{"half4 main(float2 p) {\n  switch (1) { default: default: break; }\n  return half4(1);\n}", "2:25: a switch has only one default label"},
		{"half4 main(float2 p) {\n  switch (1) { p.x; case 1: break; }\n  return half4(1);\n}", "2:16: statements in a switch must come after a case or default label"},
		{"half4 main(float2 p) {\n  case 1: return half4(1);\n}", "2:3: case label outside a switch"},
		{"half4 main(float2 p) {\n  switch (1) { case 1: continue; }\n  return half4(1);\n}", "2:24: continue outside a loop"},
	}
	for c in cases {
		got := errors_of(c[0])
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
}

@(test)
test_discard :: proc(t: ^testing.T) {
	// Discarded pixels are left untouched (the left half here, through a
	// helper function).
	src := `
void clip(float x) { if (x < 2.0) discard; }
void mainImage(out vec4 c, in vec2 p) { clip(p.x); c = vec4(1.0); }`
	m, errs, ok := compile_shadertoy(src)
	defer destroy(m)
	testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	testing.expect(t, strings.contains(m.msl, "discard_fragment();"))
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}})
	px := make([]u8, 4 * 2 * 4, context.temp_allocator)
	for &b in px {
		b = 9
	}
	run_fixed(m, block, 4, 2, px, 16)
	testing.expect_value(t, px[1 * 4], 9)
	testing.expect_value(t, px[2 * 4], 255)
	testing.expect_value(t, px[(4 + 3) * 4 + 3], 255)
}

@(test)
test_dialect_errors :: proc(t: ^testing.T) {
	shadertoy_errors :: proc(src: string) -> string {
		m, errs, ok := compile_shadertoy(src)
		defer destroy(m)
		return "" if ok else strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
	}
	// Errors point at the user's line, also on lines that use macros (an
	// argument keeps its own column, a macro body the macro's use).
	glsl := [?][2]string {
		{"#define SQ(x) ((x)*(x))\nvoid mainImage(out vec4 c, in vec2 p) {\n  float a = SQ(nope);\n  c = vec4(a);\n}", "3:16: undeclared identifier \"nope\""},
		{"#define BAD (missing * 2.0)\n\nvoid mainImage(out vec4 c, in vec2 p) {\n    c = vec4(BAD);\n}", "4:14: undeclared identifier \"missing\""},
		{"#define K 1.0\nvoid mainImage(out vec4 c, in vec2 p) {\n  c = vec4(nope);\n}", "3:12: undeclared identifier \"nope\""},
		// SkSL's features are not GLSL.
		{"uniform shader s;\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(1); }", "1:9: `shader` children are SkSL"},
		{"void mainImage(out vec4 c, in vec2 p) { c = iChannel0.eval(p); }", "1:55: .eval is SkSL"},
		{"void mainImage(out vec4 c, in vec2 p) { float2 q = p; c = vec4(q, 0, 1); }", "1:48: expected ';', found \"q\""},
		{"void mainImage(out vec4 c, in vec2 p) { c = vec4(saturate(p.x)); }", "unknown function \"saturate\""},
		{"void mainImage(out vec4 c, in vec2 p) { c = sk_FragCoord; }", "undeclared identifier \"sk_FragCoord\""},
		// The entry point.
		{"void image(out vec4 c, in vec2 p) { c = vec4(1); }", "1:1: no entry point: define void mainImage(out vec4 fragColor, in vec2 fragCoord)"},
		{"void mainImage(vec4 c, vec2 p) { }", "1:6: mainImage must be void mainImage(out vec4 fragColor, in vec2 fragCoord)"},
		{"vec4 main(vec2 p) { return vec4(1); }\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(1); }", "1:6: main is reserved in Shadertoy code"},
		{"uniform float iResolution;\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(1); }", "1:15: iResolution is a Shadertoy input of type vec3"},
		{"void mainImage(out vec4 c, in vec2 p) { vec4 x = textureSize(iChannel0, 0); }", "can not initialize vec4 x with ivec2"},
		{"ivec2 f(sampler2D s) { return textureSize(s, 0); }\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(f(iChannel0), 0, 1); }", "1:43: textureSize needs iChannel0..3 or a uniform sampler2D itself"},
	}
	for c in glsl {
		got := shadertoy_errors(c[0])
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
	// GLSL's features are not SkSL (and its preprocessor is only #version).
	sksl := [?][2]string {
		{"half4 main(float2 p) {\n  if (p.x > 1.0) discard;\n  return half4(1);\n}", "2:18: discard is not allowed in SkSL"},
		{"uniform sampler2D t;\nhalf4 main(float2 p) { return half4(1); }", "1:9: sampler2D is not SkSL"},
		{"uniform shader s;\nhalf4 main(float2 p) { return texture(s, p); }", "2:31: texture() is not SkSL"},
		{"uniform shader s;\nhalf4 main(float2 p) { return texelFetch(s, int2(p), 0); }", "2:31: texelFetch() is not SkSL"},
		{"half4 main(float2 p) { return gl_FragCoord; }", "undeclared identifier \"gl_FragCoord\""},
		{"half4 main(float2 p) { return half4(1); }\n#define X 1\n", "2:1: SkSL has no preprocessor: #define is not supported"},
		{"#ifdef X\n#endif\nhalf4 main(float2 p) { return half4(1); }", "1:1: SkSL has no preprocessor: #ifdef is not supported"},
	}
	for c in sksl {
		got := errors_of(c[0])
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
	testing.expect_value(t, errors_of("#version 300\nhalf4 main(float2 p) { return half4(1); }"), "")
}

// ---- errors -------------------------------------------------------------------------

@(test)
test_errors :: proc(t: ^testing.T) {
	cases := [?][2]string {
		{"half4 main(float2 p) {\n  return half4(1.0) +;\n}", "2:22: expected an expression"},
		{"half4 main(float2 p) {\n  return half4(nope);\n}", "2:16: undeclared identifier \"nope\""},
		{"half4 main(float2 p) {\n  float f = float2(1.0);\n  return half4(f);\n}", "2:13: can not initialize float f with float2"},
		{"uniform float u;\nhalf4 main(float2 p) {\n  u = 1.0;\n  return half4(u);\n}", "3:3: u is read-only"},
		{"float f(float x) { return g(x); }\nfloat g(float x) { return f(x); }\nhalf4 main(float2 p) { return half4(f(1.0)); }", "recursion is not supported"},
		{"void foo() {}", "no entry point: define half4 main(float2 coord)"},
		{"void main() {}", "1:6: the entry point must be half4 main(float2 coord)"},
		{"void mainImage(out vec4 c, in vec2 p) { c = vec4(1); }", "mainImage is Shadertoy's entry point"},
		{"half4 main(float2 p) {\n  float3 v = float3(1.0);\n  v.xx = float2(2.0);\n  return half4(v, 1.0);\n}", "repeats a component"},
		{"half4 main(float2 p) {\n  break;\n  return half4(1);\n}", "2:3: break outside a loop"},
		// The parser: what it expected and found (operands, not prose).
		{"half4 main(float2 p) {\n  return half4(1)", "2:18: expected ';', found end of file"},
		{"half4 main(float2 p) {\n  float2 v = p.;\n  return half4(1);\n}", "2:16: expected a field name, found \";\""},
		{"half4 main(float2 p) {\n  switch (1) { case 1 return half4(1); }\n  return half4(0);\n}", "2:23: expected ':' after the case value, found \"return\""},
		{"half4 main(float2 p) {\n  switch (1) return half4(1);\n  return half4(0);\n}", "2:14: expected '{' after switch (...), found \"return\""},
		{"half4 main(float2 p) {\n  float a[3];\n  return half4(a[3]);\n}", "3:18: index 3 is out of range"},
		// SkSL restrictions (GLSL's features: test_dialect_errors).
		{"uniform colorFilter f;\nhalf4 main(float2 p) { return half4(1); }", "only `uniform shader` children are supported"},
		{"uniform shader s;\nhalf4 f(shader x, float2 p) { return x.eval(p); }\nhalf4 main(float2 p) { return f(s, p); }", "2:9: shaders can not be parameters"},
		{"half4 main(float2 p) {\n  float x = 1.0;\n  return x.eval(p);\n}", "3:12: eval needs a `uniform shader` child, not float"},
		{"uniform shader s;\nhalf4 main(float2 p) { return s.eval(1.0); }", "s.eval takes a float2 coordinate, not float"},
		{"half4 main(float2 p) {\n  sk_FragCoord = float4(0);\n  return half4(1);\n}", "2:3: sk_FragCoord is const"},
	}
	for c in cases {
		got := errors_of(c[0])
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
	// Several errors are reported at once.
	many := errors_of("half4 main(float2 p) {\n  float a = x1;\n  float b = x2;\n  return half4(1);\n}")
	testing.expect(t, strings.contains(many, "x1") && strings.contains(many, "x2"))
}

// Errors' text lives with the module (or pipeline), not in the temp
// allocator: hosts keep errors across frames that free it.
@(test)
test_errors_outlive_temp :: proc(t: ^testing.T) {
	sources := [?]string {
		"half4 main(float2 p) {\n  float f = float2(1.0);\n  return half4(f);\n}",
		"float f(float x) { return x; }\nhalf4 main(float2 p) { return half4(f(true)); }",
		"float f(float x) { return g(x); }\nfloat g(float x) { return f(x); }\nhalf4 main(float2 p) { return half4(f(1.0)); }",
	}
	wants := [?]string{"can not initialize float f with float2", "no overload of f takes (bool)", "f -> g -> f"}
	modules: [len(sources)]^Module
	errors: [len(sources)][]Error
	for src, i in sources {
		modules[i], errors[i], _ = compile(src)
	}
	defer for m in modules {destroy(m)}
	p, perrs, _ := compile_pipeline({vertex = "out vec2 a;\nvoid main() { a = vec2(0); }", fragment = "in vec3 a;\nout vec4 c;\nvoid main() { c = vec4(a, 1); }"})
	defer destroy_pipeline(p)
	free_all(context.temp_allocator)
	junk := make([]u8, 1 << 16, context.temp_allocator)
	for &b in junk {
		b = '#'
	}
	for want, i in wants {
		got := format_errors(errors[i], context.allocator)
		defer delete(got)
		testing.expectf(t, strings.contains(got, want), "%q: got errors %q", want, got)
	}
	got := format_errors(perrs, context.allocator)
	defer delete(got)
	testing.expectf(t, strings.contains(got, "a is vec2 in the vertex shader and vec3 in the fragment shader"), "got errors %q", got)
}

// ---- SkSL ----------------------------------------------------------------------------

@(test)
test_sksl_types :: proc(t: ^testing.T) {
	near(t, eval(t, "half2 h = half2(0.5, 1.5); float2x2 m = float2x2(1.0, 2.0, 3.0, 4.0); int2 i = int2(3, -4); bool2 b = bool2(true, false); fragColor = float4(m * float2(h), float(i.x + i.y), float(b.x) + float(b.y));"), {5, 7, -1, 1})
	near(t, eval(t, "float3x2 m = float3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0); half3x3 h = half3x3(2.0); mat2 g = mat2(1.0); fragColor = float4(m[2], h[1][1], g[1][1]);"), {5, 6, 2, 1})
	near(t, eval(t, "fragColor = float4(saturate(-0.5), saturate(0.25), saturate(float2(2.0, 0.5)));"), {0, 0.25, 1, 0.5})
	near(t, eval(t, "fragColor = sk_FragCoord;", prelude = ""), {0.5, 0.5, 0, 1})
}

@(test)
test_sksl_uniforms_and_children :: proc(t: ^testing.T) {
	src := `
uniform float3 iResolution;
uniform float iTime;
uniform int iFrame;
layout(color) uniform half4 uColor;
uniform float iTimeDelta2;
uniform shader uImage;
uniform shader uOther;

half4 main(float2 coord) {
    half4 c = uImage.eval(coord * 2.0);
    return half4(c.xy, uColor.b + iTime + float(iFrame), uOther.eval(float2(1.0, 3.0)).a);
}`
	m, errs, ok := compile(src)
	defer destroy(m)
	testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	// The built-in names bind to their fixed slots; the rest are user uniforms.
	testing.expect(t, m.inputs_used >= {.Resolution, .Time, .Frame})
	_, has_time := find_uniform(m, "iTime")
	testing.expect(t, !has_time)
	u, found := find_uniform(m, "uColor")
	testing.expect(t, found && u.offset == OFFSET_USER)
	testing.expect_value(t, m.num_samplers, 2)
	testing.expect_value(t, m.channel_names[0], "uImage")
	testing.expect_value(t, m.channel_names[1], "uOther")
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}, time = 0.5, frame = 2, channel_resolution = {{16, 8, 1}, {4, 4, 1}, {}, {}}})
	set_uniform(m, block, "uColor", {0, 0, 0.25, 1})
	// The channel sees uv = coord / child size: report it back.
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out, {make_uv_channel(16, 8, 0), make_uv_channel(4, 4, 1)})
	// Pixel (1, 1): coord (1.5, 1.5), uImage at (3, 3) / (16, 8); uOther at (1, 3) / (4, 4) on channel 1.
	near(t, out[5], {3.0 / 16, 3.0 / 8, 2.75, 1})
}

// `return child.eval(T(...))`: lowering eval grows the expression array; the
// rewrite of the call must land in the grown array (it once wrote into the
// old one and failed with "eval takes [3] arguments, got 2").
@(test)
test_sksl_return_eval_of_constructor :: proc(t: ^testing.T) {
	src := `
uniform float3 iResolution;
uniform shader uScene;
half4 main(float2 coord) {
  return uScene.eval(float2(iResolution.x - coord.x, coord.y));
}`
	m, errs, ok := compile(src)
	defer destroy(m)
	testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}, channel_resolution = {{4, 2, 1}, {}, {}, {}}})
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out, {make_uv_channel(4, 2, 0)})
	// Pixel (0, 1): coord (0.5, 1.5), mirrored to (3.5, 1.5) / (4, 2).
	near(t, out[4], {3.5 / 4, 1.5 / 2, 0, 0})
}

// saturate() and eval() append to u.ids while the enclosing call's arguments
// and the enclosing statement list are being checked.
@(test)
test_sksl_ids_grow_inside_args_and_blocks :: proc(t: ^testing.T) {
	src := `
uniform float3 iResolution;
uniform shader uScene;
float g = max(saturate(-1.0), saturate(0.25));
half4 main(float2 coord) {
  float a = max(saturate(coord.x - 10.0), min(saturate(2.0), saturate(0.5)));
  {
    float b = saturate(1.5);
    a += b * max(uScene.eval(coord).x, saturate(-3.0));
  }
  return half4(a, g, uScene.eval(float2(saturate(9.0), saturate(-9.0))).xy);
}`
	m, errs, ok := compile(src)
	defer destroy(m)
	testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}, channel_resolution = {{4, 2, 1}, {}, {}, {}}})
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out, {make_uv_channel(4, 2, 0)})
	// Pixel (1, 0): a = 0.5 + 1 * eval((1.5, 0.5)).x; eval((1, 0)).xy clamps y=0 to 0.5/2.
	near(t, out[1], {0.5 + 1.5 / 4, 0.25, 1.0 / 4, 0.5 / 2})
}

// ---- builtins on the CPU ------------------------------------------------------------

@(test)
test_builtin_math :: proc(t: ^testing.T) {
	near(t, eval(t, "fragColor = vec4(radians(180.0), degrees(3.14159265), sin(0.5), cos(0.5));"), {math.PI, 180, math.sin(f32(0.5)), math.cos(f32(0.5))}, 1e-4)
	near(t, eval(t, "fragColor = vec4(tan(0.3), asin(0.5), acos(0.5), atan(2.0));"), {math.tan(f32(0.3)), math.asin(f32(0.5)), math.acos(f32(0.5)), math.atan(f32(2))}, 1e-5)
	near(t, eval(t, "fragColor = vec4(atan(1.0, -1.0), sinh(1.0), cosh(1.0), tanh(0.5));"), {math.atan2(f32(1), -1), math.sinh(f32(1)), math.cosh(f32(1)), math.tanh(f32(0.5))}, 1e-5)
	near(t, eval(t, "fragColor = vec4(asinh(1.0), acosh(2.0), atanh(0.5), pow(2.0, 10.0));"), {0.8813736, 1.3169579, 0.5493061, 1024}, 1e-4)
	near(t, eval(t, "fragColor = vec4(exp(1.0), log(10.0), exp2(3.0), log2(8.0));"), {math.e, math.ln(f32(10)), 8, 3}, 1e-5)
	near(t, eval(t, "fragColor = vec4(sqrt(2.0), inversesqrt(4.0), abs(-3.0), sign(-2.0));"), {math.SQRT_TWO, 0.5, 3, -1}, 1e-6)
	near(t, eval(t, "fragColor = vec4(floor(-1.5), ceil(-1.5), fract(-1.25), trunc(-1.5));"), {-2, -1, 0.75, -1})
	near(t, eval(t, "fragColor = vec4(round(2.6), roundEven(2.5), roundEven(3.5), mod(-1.5, 1.0));"), {3, 2, 4, 0.5})
	near(t, eval(t, "fragColor = vec4(min(1.0, 2.0), max(vec2(1.0, 5.0), 3.0), clamp(7.0, 0.0, 5.0));"), {1, 3, 5, 5})
	near(t, eval(t, "fragColor = vec4(mix(0.0, 10.0, 0.25), step(0.5, 0.4), step(0.5, 0.6), smoothstep(0.0, 1.0, 0.5));"), {2.5, 0, 1, 0.5})
	near(t, eval(t, "fragColor = vec4(mix(vec2(1.0, 2.0), vec2(3.0, 4.0), bvec2(true, false)), float(isnan(sqrt(-1.0))), float(isinf(1.0 / 0.0)));"), {3, 2, 1, 1})
	near(t, eval(t, "fragColor = vec4(mod(vec2(5.5, -5.5), 2.0), clamp(vec2(-1.0, 2.0), vec2(0.0), vec2(1.0)));"), {1.5, 0.5, 0, 1})
}

@(test)
test_builtin_geometry :: proc(t: ^testing.T) {
	near(t, eval(t, "fragColor = vec4(length(vec3(1.0, 2.0, 2.0)), distance(vec2(1.0), vec2(4.0, 5.0)), dot(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0)), 0.0);"), {3, 5, 32, 0})
	near(t, eval(t, "fragColor = vec4(cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)), 0.0);"), {0, 0, 1, 0})
	near(t, eval(t, "fragColor = vec4(normalize(vec3(3.0, 0.0, 4.0)), 0.0);"), {0.6, 0, 0.8, 0}, 1e-6)
	near(t, eval(t, "fragColor = vec4(faceforward(vec2(1.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 0.0)), reflect(vec2(1.0, -1.0), vec2(0.0, 1.0)));"), {-1, 0, 1, 1})
	r := eval(t, "fragColor = vec4(refract(normalize(vec2(1.0, -1.0)), vec2(0.0, 1.0), 0.5), refract(vec2(1.0, 0.0), vec2(0.0, 1.0), 2.0));")
	near(t, r, {0.35355338, -0.9354143, 0, 0}, 1e-5)
}

@(test)
test_builtin_matrix :: proc(t: ^testing.T) {
	near(t, eval(t, "mat2 m = mat2(1.0, 2.0, 3.0, 4.0); fragColor = vec4(m * vec2(1.0, 1.0), vec2(1.0, 1.0) * m);"), {4, 6, 3, 7})
	near(t, eval(t, "mat2 m = mat2(1.0, 2.0, 3.0, 4.0); mat2 i = inverse(m); fragColor = vec4(i[0], i[1]);"), {-2, 1, 1.5, -0.5}, 1e-5)
	near(t, eval(t, "mat3 m = mat3(2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 4.0); mat3 i = inverse(m) * m; fragColor = vec4(i[0][0], i[1][1], i[2][0], determinant(m));"), {1, 1, 0, 24}, 1e-5)
	near(t, eval(t, "mat4 m = mat4(2.0); m[3] = vec4(1.0, 2.0, 3.0, 1.0); mat4 i = inverse(m); fragColor = vec4(i[3].xyz, determinant(m));"), {-0.5, -1, -1.5, 8}, 1e-5)
	near(t, eval(t, "mat2x3 m = outerProduct(vec3(1.0, 2.0, 3.0), vec2(4.0, 5.0)); mat3x2 tr = transpose(m); fragColor = vec4(m[1][2], tr[2][1], matrixCompMult(mat2(2.0), mat2(3.0))[0][0], mat2(mat3(5.0))[1][1]);"), {15, 15, 6, 5})
	near(t, eval(t, "mat2 a = mat2(1.0, 2.0, 3.0, 4.0); mat2 b = a * a; fragColor = vec4(b[0], b[1]);"), {7, 10, 15, 22})
}

@(test)
test_builtin_relational_and_bits :: proc(t: ^testing.T) {
	near(t, eval(t, "bvec3 b = lessThan(vec3(1.0, 2.0, 3.0), vec3(2.0)); fragColor = vec4(vec3(b), float(any(b)) + float(all(b)) * 2.0);"), {1, 0, 0, 1})
	near(t, eval(t, "bvec2 e = equal(ivec2(1, 2), ivec2(1, 3)); fragColor = vec4(vec2(e), vec2(not(e)));"), {1, 0, 0, 1})
	near(t, eval(t, "fragColor = vec4(float(floatBitsToInt(1.0)), float(floatBitsToUint(-0.0) >> 31u), intBitsToFloat(1065353216), uintBitsToFloat(0x40000000u));"), {1065353216, 1, 1, 2})
	near(t, eval(t, "int a = -7; fragColor = vec4(float(a / 2), float(a % 3), float(abs(a)), float(sign(a)));"), {-3, -1, 7, -1})
	near(t, eval(t, "uint u = 0xF0u; fragColor = vec4(float(u >> 4u), float(u & 0x3Cu), float(u | 1u), float(~u & 0xFFu));"), {15, 48, 241, 15})
	near(t, eval(t, "int i = 1 << 4; i ^= 3; fragColor = vec4(float(i), float(-8 >> 1), float(min(3, -2)), float(clamp(10u, 2u, 5u)));"), {19, -4, -2, 5})
}

@(test)
test_derivatives :: proc(t: ^testing.T) {
	// Shadertoy's fragCoord grows upwards.
	near(t, eval_at(t, "fragColor = vec4(dFdx(fragCoord.x), dFdy(fragCoord.y), fwidth(fragCoord.x * 3.0), 0.0);", 1, 1), {1, -1, 3, 0})
	src := "half4 main(float2 p) { return half4(dFdx(p.x), dFdy(p.y), 0.0, 1.0); }"
	m, _, ok := compile(src)
	defer destroy(m)
	testing.expect(t, ok)
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}})
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out)
	near(t, out[5], {1, 1, 0, 1})
}

@(test)
test_control_flow :: proc(t: ^testing.T) {
	near(t, eval(t, `
int count = 0;
for (int i = 0; i < 10; i++) {
    if (i == 2) continue;
    if (i == 6) break;
    count += i;
}
int j = 0;
do { j += 3; } while (j < 10);
int w = 5;
while (w > 0) { w -= 2; }
fragColor = vec4(float(count), float(j), float(w), 0.0);
`), {13, 12, -1, 0})
	near(t, eval(t, "float x = first(5.0); fragColor = vec4(x, 0.0, 0.0, 0.0);", prelude = `
float first(float n) {
    for (int i = 0; i < 100; i++) {
        if (float(i) * 2.0 > n) return float(i);
    }
    return -1.0;
}`), {3, 0, 0, 0})
	// Per-pixel divergence: the left half takes the branch.
	src := "if (fragCoord.x < 2.0) { return half4(1.0); } fragColor = vec4(0.5);"
	near(t, eval_at(t, src, 0, 0), {1, 1, 1, 1})
	near(t, eval_at(t, src, 3, 0), {0.5, 0.5, 0.5, 0.5})
	// Short circuit: the right side runs only where needed.
	near(t, eval(t, "int n = 0; bool b = false && bump(n); bool c = true || bump(n); bool d = true && bump(n); fragColor = vec4(float(n), float(b), float(c), float(d));", prelude = "bool bump(inout int n) { n++; return true; }"), {1, 0, 1, 1})
}

@(test)
test_structs_arrays_params :: proc(t: ^testing.T) {
	near(t, eval(t, `
S s = S(vec2(1.0, 2.0), 3.0);
s.v.y += 1.0;
float a[4] = float[4](1.0, 2.0, 3.0, 4.0);
int k = int(fragCoord.x) + 1;
a[k] = 10.0;
vec3 r;
split(vec3(5.0, 6.0, 7.0), r.x, r.yz);
fragColor = vec4(s.v.y + s.f, a[1], r.x + r.z, float(a.length()));
`, prelude = `
struct S { vec2 v; float f; };
void split(vec3 v, out float a, out vec2 b) { a = v.x; b = v.yz; }
`), {6, 10, 12, 4})
}

// The CPU lowering reads values in place where it can (an unwritten
// parameter, a variable initialized from a value made for it); where the
// source would see a difference it copies.
@(test)
test_values_in_place :: proc(t: ^testing.T) {
	// A global the function writes, passed to it: the parameter keeps the
	// value at the call.
	near(t, eval(t, "float r = keep(g); fragColor = vec4(r, g, 0.0, 0.0);", prelude = `
float g = 1.0;
float keep(float x) { g = 5.0; return x; }
`), {1, 5, 0, 0})
	// A parameter the function writes is its own; a variable initialized from
	// a constant does not change the constant.
	near(t, eval(t, "float a = 2.0; float b = bump(a); float c = 2.0; c += 1.0; fragColor = vec4(a, b, c, 2.0);", prelude = `
float bump(float x) { x += 1.0; return x; }
`), {2, 3, 3, 2})
	// A returned parameter is the argument's value at the call, though the
	// caller assigns the argument before using it.
	near(t, eval(t, "float a = 1.0; float r = same(a) + (a = 5.0); fragColor = vec4(r, a, 0.0, 0.0);", prelude = `
float same(float x) { return x; }
`), {6, 5, 0, 0})
}

@(test)
test_uniforms :: proc(t: ^testing.T) {
	src := `
uniform float uA;
uniform float3 uB;
uniform float2 uArr[2];
uniform float2x2 uM;
uniform bool uFlag;
half4 main(float2 p) {
    if (p.x > 2.0) return half4(0.0);
    float2 m = uM * float2(1.0, 0.0);
    return half4(uA + uArr[1].y, uB.z, m.y, uFlag ? 1.0 : 0.0);
}`
	m, errs, ok := compile(src)
	defer destroy(m)
	testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	// Odin/scalar offsets after the built-ins.
	expect_uniform :: proc(t: ^testing.T, m: ^Module, name: string, offset, stride: int) {
		u, found := find_uniform(m, name)
		testing.expectf(t, found && u.offset == offset && u.stride == stride, "%s: %v", name, u)
	}
	expect_uniform(t, m, "uA", OFFSET_USER, 0)
	expect_uniform(t, m, "uB", OFFSET_USER + 4, 0)
	expect_uniform(t, m, "uArr", OFFSET_USER + 16, 8)
	expect_uniform(t, m, "uM", OFFSET_USER + 32, 0)
	expect_uniform(t, m, "uFlag", OFFSET_USER + 48, 0)
	testing.expect_value(t, m.block_size, OFFSET_USER + 56)
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {4, 2, 1}})
	set_uniform(m, block, "uA", {1})
	set_uniform(m, block, "uB", {0, 0, 5})
	set_uniform(m, block, "uArr", {2, 3}, 1)
	set_uniform(m, block, "uM", {7, 8, 9, 10})
	set_uniform(m, block, "uFlag", {1})
	px := make([]u8, 4 * 2 * 4, context.temp_allocator)
	for &b in px {
		b = 9
	}
	run_fixed(m, block, 4, 2, px, 16)
	// x = 0: (1 + 3, 5, 8, 1) clamped to bytes; x = 3: transparent.
	testing.expect_value(t, px[0], 255)
	testing.expect_value(t, px[3], 255)
	testing.expect_value(t, px[3 * 4 + 3], 0)
	f := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, f)
	near(t, f[0], {4, 5, 8, 1})
	// The MSL struct carries the same layout.
	testing.expect(t, strings.contains(m.msl, "packed_float3 ok_uB;"))
	testing.expect(t, strings.contains(m.msl, "packed_float2 ok_uArr[2];"))
	testing.expect(t, strings.contains(m.msl, "float2x2 ok_uM;"))
}

// ---- corpus -------------------------------------------------------------------------

// testdata/ by extension (SOURCE_EXTENSIONS).
@(private = "file")
compile_path :: proc(path: string, src: []u8) -> (^Module, []Error, bool) {
	options, _ := options_of_path(path)
	return compile(string(src), options)
}

@(private = "file")
corpus :: proc() -> []string {
	infos, _ := os.read_all_directory_by_path("testdata", context.temp_allocator)
	out := make([dynamic]string, context.temp_allocator)
	for fi in infos {
		if _, known := options_of_path(fi.name); known {
			append(&out, fi.fullpath)
		}
	}
	return out[:]
}

@(test)
test_corpus :: proc(t: ^testing.T) {
	files := corpus()
	testing.expect(t, len(files) >= 15)
	for path in files {
		src, _ := os.read_entire_file(path, context.temp_allocator)
		m, errs, ok := compile_path(path, src)
		testing.expectf(t, ok, "%s:\n%s", path, format_errors(errs, context.temp_allocator))
		if ok {
			testing.expect(t, len(m.spirv) > 5 && m.spirv[0] == 0x07230203)
			ret := "void" if m.stage == .Compute else "Oksl_Out"
			entry := fmt.tprintf("%s %s oksl_main(", STAGE_RULES[m.stage].msl_qualifier, ret)
			testing.expectf(t, strings.contains(m.msl, entry), "%s: no %s", path, entry)
			// Internal names ($channel_resolution) are not MSL identifiers.
			testing.expectf(t, !strings.contains(m.msl, "$"), "%s: '$' in MSL", path)
			if m.stage == .Fragment {
				block := alloc_block(m.block_size)
				write_builtins(block, {resolution = {32, 16, 1}, time = 1, channel_resolution = {{8, 8, 1}, {8, 8, 1}, {8, 8, 1}, {8, 8, 1}}})
				px := make([]u8, 32 * 16 * 4, context.temp_allocator)
				run(&m.program, block, 32, 16, px, 32 * 4, temp_scratch())
			}
		}
		destroy(m)
	}
}

@(private = "file")
spirv_files: int

// spirv-val is a development tool: tests that use it skip without it.
@(private = "file")
have_spirv_val :: proc() -> bool {
	_, _, _, err := os.process_exec({command = {"spirv-val", "--version"}}, context.temp_allocator)
	return err == nil
}

@(private = "file")
expect_valid_spirv :: proc(t: ^testing.T, name: string, words: []u32, loc := #caller_location) {
	dir := os.temp_directory(context.temp_allocator) or_else "/tmp"
	// Tests run in parallel: one file per validation.
	out := fmt.tprintf("%s/oksl_test_%d_%d.spv", dir, os.get_pid(), sync.atomic_add(&spirv_files, 1))
	_ = os.write_entire_file(out, ([^]u8)(raw_data(words))[:len(words) * 4])
	state, stdout, stderr, err := os.process_exec({command = {"spirv-val", "--target-env", "vulkan1.3", "--scalar-block-layout", out}}, context.temp_allocator)
	testing.expectf(t, err == nil && state.exit_code == 0, "%s: %s%s", name, stdout, stderr, loc = loc)
	os.remove(out)
}

// Validates every corpus module with spirv-val.
@(test)
test_corpus_spirv_val :: proc(t: ^testing.T) {
	if !have_spirv_val() {
		fmt.println("spirv-val not installed; skipping")
		return
	}
	for path in corpus() {
		src, _ := os.read_entire_file(path, context.temp_allocator)
		m, _, ok := compile_path(path, src)
		if ok {
			expect_valid_spirv(t, path, m.spirv)
		}
		destroy(m)
	}
}

// ---- GLSL fragment shaders ----------------------------------------------------------

// Several outputs, a flat integer input, implicit locations around an
// explicit one: reflection, the backends' interface and the CPU's
// varyings and targets.
@(test)
test_glsl_fragment :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
in vec2 ramp;                              // location 1: 0 is taken
layout(location = 0) flat in ivec2 id;
layout(location = 1) out vec4 second;
layout(location = 0) out vec4 first;
layout(location = 2) out uvec2 count;
void main() {
    first = vec4(ramp, gl_FragCoord.xy);
    second = vec4(vec2(id), 0.0, 1.0);
    count = uvec2(gl_FragCoord.xy);
}`
	m, errs, ok := compile_glsl(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(m.stage_inputs), 2)
	testing.expect_value(t, len(m.stage_outputs), 3)
	for v in m.stage_inputs {
		switch v.name {
		case "ramp":
			testing.expect(t, v.location == 1 && !v.flat && v.type == vec_type(.Float, 2))
		case "id":
			testing.expect(t, v.location == 0 && v.flat && v.type == vec_type(.Int, 2))
		case:
			testing.expectf(t, false, "unexpected input %s", v.name)
		}
	}
	for want in ([]string{"[[user(locn1)]]", "[[user(locn0), flat]]", "[[position]]", "[[color(1)]]", "[[color(2)]]", "fragment Oksl_Out oksl_main("}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_glsl_fragment", m.spirv)
	}

	// 8x2 pixels: ramp = (x, 2y) at pixel centres, id = (3, 4) everywhere.
	W, H :: 8, 2
	targets: [3][W * H][4]f32
	slices := [3][][4]f32{targets[0][:], targets[1][:], targets[2][:]}
	varyings := []Varying{{a = {3, 4, 0, 0}}, {dx = {1, 0, 0, 0}, dy = {0, 2, 0, 0}}}
	block := alloc_block(m.block_size)
	run_targets_fixed(m, block, W, H, slices[:], opts = {varyings = varyings})
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := y * W + x
			px, py := f32(x) + 0.5, f32(y) + 0.5
			near(t, targets[0][i], {px, 2 * py, px, py})
			near(t, targets[1][i], {3, 4, 0, 1})
			near(t, targets[2][i], {f32(x), f32(y), 0, 1})
		}
	}
}

// texture() in a fragment shader samples at the level its uv derivatives
// pick in the channel's texels (one per quad), plus the bias; a channel
// without a size samples at the bias, and a vertex shader's texture() at
// level 0. textureSize and texelFetch read the sizes the host gives.
@(test)
test_glsl_texture_lod :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
in vec2 st;
uniform sampler2D a;
uniform sampler2D b;
uniform sampler2D c;
layout(location = 0) out vec4 implicit;
layout(location = 1) out vec4 biased;
layout(location = 2) out vec4 unsized;
layout(location = 3) out vec4 sized;
layout(location = 4) out vec4 fetched;
void main() {
    implicit = texture(a, st);
    biased = texture(b, st, 1.0);
    unsized = texture(c, st, 0.5);
    sized = vec4(textureSize(a, 0), textureSize(b, 2));
    fetched = texelFetch(b, ivec2(3, 1), 2);
}`
	m, errs, ok := compile_glsl(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	for want in ([]string{"tables.tex2d[", ".sample(oksl_smp[", ", g.in_st, bias(0.0f))", ".get_width(uint(2))"}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_glsl_texture_lod", m.spirv)
	}
	// st steps 1/16 across and 1/8 down a pixel: 4 x 4 texels of a
	// (64x32, lod 2), 1 x 2 of b (16x16, lod 1 + bias 1 = 2), and 16x8 of c (bias 0.5).
	W, H :: 8, 2
	targets: [5][W * H][4]f32
	slices := [5][][4]f32{targets[0][:], targets[1][:], targets[2][:], targets[3][:], targets[4][:]}
	varyings := []Varying{{dx = {1.0 / 16, 0, 0, 0}, dy = {0, 1.0 / 8, 0, 0}}}
	textures := [3]Channel_Image {
		make_uv_channel(64, 32, 0, mip_count = 6, filter = .Nearest),
		make_uv_channel(16, 16, 1, mip_count = 5, filter = .Nearest),
		make_uv_channel(16, 8, 2, mip_count = 2, filter = .Nearest),
	}
	block := alloc_block(m.block_size)
	run_targets_fixed(m, block, W, H, slices[:], textures[:], {varyings = varyings})
	for i in 0 ..< W * H {
		st := [2]f32{(f32(i % W) + 0.5) / 16, (f32(i / W) + 0.5) / 8}
		near(t, targets[0][i], {st.x, st.y, 2, 0})
		bx := (f32(int(st.x * 4)) + 0.5) / 4
		by := (f32(int(st.y * 4)) + 0.5) / 4
		near(t, targets[1][i], {bx, by, 2, 1})
		near(t, targets[2][i], ref_bound_sample(&textures[2], st.x, st.y, 0.5))
		near(t, targets[3][i], {64, 32, 4, 4})
		near(t, targets[4][i], {3.5 / 4, 1.5 / 4, 2, 1})
	}

	vs := `#version 310 es
uniform sampler2D t;
out vec4 v;
void main() { vec2 p = float(gl_VertexID) == 0.0 ? vec2(0.25, 0.5) : vec2(0.75, 0.25); v = texture(t, p); gl_Position = vec4(p, 0.0, 1.0); }`
	vm, verrs, vok := compile_glsl(vs, {stage = .Vertex})
	defer destroy(vm)
	if !testing.expectf(t, vok, "%s", format_errors(verrs, context.temp_allocator)) {
		return
	}
	testing.expectf(t, strings.contains(vm.msl, "level(0.0f)"), "vertex MSL samples level 0")
	points := [2][2]f32{{0.25, 0.5}, {0.75, 0.25}}
	positions: [2][4]f32
	vary := make([]f32, 2 * vm.varying_floats, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	vblock := alloc_block(max(vm.block_size, 16))
	run_vertex_fixed(vm, vblock, 2, positions[:], vary, &scratch, textures[:1])
	for i in 0 ..< 2 {
		r := vary[i * vm.varying_floats:]
		tx := (f32(int(points[i].x * 64)) + 0.5) / 64
		ty := (f32(int(points[i].y * 32)) + 0.5) / 32
		near(t, {r[0], r[1], r[2], r[3]}, {tx, ty, 0, 0})
	}
}

@(test)
test_glsl_fragment_errors :: proc(t: ^testing.T) {
	glsl_errors :: proc(src: string) -> string {
		m, errs, ok := compile_glsl(src)
		defer destroy(m)
		return "" if ok else strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
	}
	cases := [?][2]string {
		{"layout(location = 0) out vec4 a;\nlayout(location = 0) out vec4 b;\nvoid main() {}", "2:31: output location 0 is already used by a"},
		{"out vec4 a;\nout vec4 b;\nvoid main() {}", "1:10: with several outputs, a needs layout(location = N)"},
		{"layout(location = 9) out vec4 c;\nvoid main() {}", "1:31: output location 9 is out of range (0..7)"},
		{"in ivec2 i;\nvoid main() {}", "1:10: integer input i needs the flat qualifier"},
		{"in vec4 x = vec4(1);\nvoid main() {}", "1:9: input variable x can not have an initializer"},
		{"out mat2 m;\nvoid main() {}", "1:10: output variable m can not be mat2"},
		{"out bool b;\nvoid main() {}", "1:10: output variable b can not be bool"},
		{"varying vec2 v;\nvoid main() {}", "1:1: varying variables are GLSL ES 1.0"},
		{"in vec2 uv;\nvoid main() { uv = vec2(0); }", "2:15: uv is read-only"},
		{"out vec4 c;\nvoid main() { gl_FragCoord = vec4(0); }", "2:15: gl_FragCoord is read-only"},
		{"out vec4 c;\nvoid f() {}", "1:1: no entry point: define void main()"},
		{"out vec4 c;\nvec4 main() { return vec4(1); }", "2:6: the entry point must be void main()"},
		{"out vec4 f() { return vec4(1); }\nvoid main() {}", "1:10: a function can not be const, uniform, in or out"},
		{"out vec4 c;\nvoid main() { c = mainImage; }", "undeclared identifier \"mainImage\""},
	}
	for c in cases {
		got := glsl_errors(c[0])
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
	// The layer profiles have no stage variables.
	testing.expect(t, strings.contains(errors_of("in float2 x;\nhalf4 main(float2 p) { return half4(1); }"), "1:1: global 'in' variables are not supported"))
	m, errs, ok := compile_shadertoy("out vec4 c;\nvoid mainImage(out vec4 o, in vec2 p) { o = vec4(1); }")
	defer destroy(m)
	testing.expect(t, !ok && strings.contains(format_errors(errs, context.temp_allocator), "1:1: global 'out' variables are not supported"))
}

// The interpreter reads consecutive swizzles (.xy, .yzw) in place; a
// swizzled store from the same variable must still see the old values.
@(test)
test_swizzle_overlap :: proc(t: ^testing.T) {
	near(t, eval(t, "float4 v = float4(1.0, 2.0, 3.0, 4.0); v.yzw = v.xyz; fragColor = v;"), {1, 1, 2, 3})
	near(t, eval(t, "float4 v = float4(1.0, 2.0, 3.0, 4.0); v.xyz = v.yzw; fragColor = v;"), {2, 3, 4, 4})
	near(t, eval(t, "float4 v = float4(1.0, 2.0, 3.0, 4.0); v.zw = v.xy; v.xy = v.zw; fragColor = v;"), {1, 2, 1, 2})
	near(t, eval(t, "float4 v = float4(1.0, 2.0, 3.0, 4.0); float2 a = v.yz; v.y = 9.0; fragColor = float4(a, v.yz);"), {2, 3, 9, 3})
	near(t, eval(t, "float2x2 m = float2x2(1.0, 2.0, 3.0, 4.0); m[1].yx = m[1].xy; fragColor = float4(m[0], m[1]);"), {1, 2, 4, 3})
}

// ---- vertex shaders and pipelines ---------------------------------------------------

// three.js's ShaderMaterial prefixes (abridged): #defines that rename
// keywords and built-ins, and declarations the shader may not use.
@(private = "file")
THREE_VERTEX_PRELUDE :: `#define varying out
#define texture2D texture
precision highp float;
uniform mat4 modelMatrix;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform mat3 normalMatrix;
uniform vec3 cameraPosition;
`

@(private = "file")
THREE_FRAGMENT_PRELUDE :: `#define varying in
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
#define texture2D texture
precision highp float;
uniform mat4 viewMatrix;
uniform vec3 cameraPosition;
`

@(test)
test_pipeline :: proc(t: ^testing.T) {
	// Pipeline with matching fixed-rule uniforms + samplers across stages, using
	// preludes whose unused declarations are excluded from both stages.
	vs := `varying vec2 vUv;
varying vec3 vNormal;
uniform vec3 color;
uniform float time;
uniform sampler2D map;
void main() {
    vec3 position = vec3(float(gl_VertexID), 0.0, 0.0);
    vec3 normal = vec3(0.0, 0.0, 1.0);
    vec2 uv = vec2(float(gl_VertexID), 0.0);
    vNormal = normalize(normalMatrix * normal);
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position + normal * sin(time), 1.0) + vec4(color, 1.0) * 0.0 + texture2D(map, uv) * 0.0;
}`
	// The fragment shader declares the varyings in the other order, and uses
	// matching loose uniforms in the same order with projectionMatrix/modelViewMatrix/normalMatrix unused or shared.
	vs_shared := `varying vec2 vUv;
varying vec3 vNormal;
uniform vec3 color;
uniform float time;
uniform sampler2D map;
void main() {
    vec3 position = vec3(float(gl_VertexID), 0.0, 0.0);
    vNormal = vec3(0.0, 0.0, 1.0);
    vUv = vec2(float(gl_VertexID), 0.0);
    gl_Position = vec4(position + color * 0.0 + vec3(0.0, 0.0, sin(time)), 1.0) + texture2D(map, vUv) * 0.0;
}`
	fs := `varying vec3 vNormal;
varying vec2 vUv;
uniform vec3 color;
uniform float time;
uniform sampler2D map;
void main() {
    gl_FragColor = vec4(color * texture2D(map, vUv).rgb * max(vNormal.z, 0.0) + vec3(0.0, 0.0, time * 0.0), 1.0);
    if (!gl_FrontFacing) gl_FragColor.rgb *= 0.5;
}`
	p, errs, ok := compile_pipeline({vertex = vs_shared, fragment = fs, vertex_prelude = THREE_VERTEX_PRELUDE, fragment_prelude = THREE_FRAGMENT_PRELUDE})
	defer destroy_pipeline(p)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, p.vertex.stage, Stage.Vertex)
	testing.expect_value(t, p.fragment.stage, Stage.Fragment)
	off, ct, color_found := uniform_offset(p.fragment, "color")
	testing.expect(t, color_found && off == 0 && ct == vec_type(.Float, 3))
	testing.expect_value(t, p.fragment.num_samplers, 1)
	// Standalone vertex compile checks only used uniforms from prelude + source enter the record.
	vm, verrs, vok := compile_glsl(vs, {stage = .Vertex, prelude = THREE_VERTEX_PRELUDE})
	defer destroy(vm)
	if testing.expectf(t, vok, "%s", format_errors(verrs, context.temp_allocator)) {
		want_uniforms := [?]struct {
			name:   string,
			offset: int,
		}{{"modelViewMatrix", 0}, {"projectionMatrix", 64}, {"normalMatrix", 128}, {"color", 164}, {"time", 176}}
		testing.expect_value(t, len(vm.uniforms), len(want_uniforms))
		for w in want_uniforms {
			uoff, _, ufound := uniform_offset(vm, w.name)
			testing.expectf(t, ufound && uoff == w.offset, "%s at %d (found %v), want %d", w.name, uoff, ufound, w.offset)
		}
		_, _, found := uniform_offset(vm, "modelMatrix")
		testing.expect(t, !found)
		testing.expect_value(t, vm.block_size, 192)
	}
	// Each varying has one location in both stages.
	for fin in p.fragment.stage_inputs {
		matched := false
		for vout in p.vertex.stage_outputs {
			if vout.name == fin.name {
				matched = true
				testing.expectf(t, vout.location == fin.location && vout.type == fin.type, "%s: vertex %d, fragment %d", fin.name, vout.location, fin.location)
			}
		}
		testing.expectf(t, matched, "%s unmatched", fin.name)
	}
	testing.expect_value(t, len(p.fragment.stage_outputs), 1)
	for want in ([]string{"vertex Oksl_Out oksl_main(", "oksl_vertex_id [[vertex_id]]", "[[position]]", "[[user(locn1)]]"}) {
		testing.expectf(t, strings.contains(p.vertex.msl, want), "vertex MSL lacks %s", want)
	}
	testing.expect(t, strings.contains(p.fragment.msl, "[[front_facing]]"))
	if have_spirv_val() {
		expect_valid_spirv(t, "pipeline vertex", p.vertex.spirv)
		expect_valid_spirv(t, "pipeline fragment", p.fragment.spirv)
	}
}

@(test)
test_pipeline_errors :: proc(t: ^testing.T) {
	pipeline_errors :: proc(vs, fs: string, vp := "", fp := "") -> string {
		p, errs, ok := compile_pipeline({vertex = vs, fragment = fs, vertex_prelude = vp, fragment_prelude = fp})
		defer destroy_pipeline(p)
		return "" if ok else strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
	}
	VS :: "out vec2 a;\nflat out int k;\nvoid main() { a = vec2(0); k = 1; gl_Position = vec4(0); }"
	cases := [?][3]string {
		{VS, "in vec2 b;\nout vec4 c;\nvoid main() { c = vec4(b, 0, 1); }", "Fragment:1:9: fragment input b is not an output of the vertex shader"},
		{VS, "in vec3 a;\nout vec4 c;\nvoid main() { c = vec4(a, 1); }", "Fragment:1:9: a is vec2 in the vertex shader and vec3 in the fragment shader"},
		{VS, "in float k;\nout vec4 c;\nvoid main() { c = vec4(k); }", "Fragment:1:10: k is int in the vertex shader and float in the fragment shader"},
		{"out vec2 a;\nvoid main() { a = vec2(0); }", "flat in vec2 a;\nout vec4 c;\nvoid main() { c = vec4(a, 0, 1); }", "Fragment:1:14: a must be flat in both shaders or in neither"},
		{"out int k;\nvoid main() { k = 1; }", "flat in int k;\nout vec4 c;\nvoid main() { c = vec4(k); }", "Vertex:1:9: integer output k needs the flat qualifier"},
		// The vertex stage has no fragment features.
		{"void main() { discard; }", "out vec4 c;\nvoid main() { c = vec4(1); }", "Vertex:1:15: discard is only available in fragment shaders"},
		{"out float d;\nvoid main() { d = dFdx(1.0); }", "out vec4 c;\nvoid main() { c = vec4(1); }", "Vertex:2:19: dFdx is only available in fragment shaders"},
		{"void main() { gl_Position = gl_FragCoord; }", "out vec4 c;\nvoid main() { c = vec4(1); }", "Vertex:1:29: undeclared identifier \"gl_FragCoord\""},
		{"void main() { }", "out vec4 c;\nvoid main() { gl_Position = vec4(1); }", "Fragment:2:15: undeclared identifier \"gl_Position\""},
		{"void main() { }", "out vec4 c;\nvoid main() { c = vec4(1); }", ""},
		{"void f() { }", "out vec4 c;\nvoid main() { c = vec4(1); }", "Vertex:1:1: no entry point: define void main()"},
		// Fixed-rule mismatch: different uniforms per stage (Finding 1).
		{
			"uniform mat4 m;\nvoid main() { gl_Position = m[0]; }",
			"uniform vec3 c;\nout vec4 o;\nvoid main() { o = vec4(c, 1); }",
			"Vertex:1:14: uniform m is used in the vertex shader but not in the fragment shader; use a shared push block\nFragment:1:14: uniform c is used in the fragment shader but not in the vertex shader; use a shared push block",
		},
		// Case (a): both declare color + time, vertex reads only time while fragment reads both.
		{
			"uniform vec4 color;\nuniform float time;\nvoid main() { gl_Position = vec4(time); }",
			"uniform vec4 color;\nuniform float time;\nout vec4 o;\nvoid main() { o = color + vec4(time); }",
			"Fragment:1:14: uniform color is used in the fragment shader but not in the vertex shader; use a shared push block",
		},
		// Case (b): both use color + time, declared in opposite order.
		{
			"uniform float time;\nuniform vec4 color;\nvoid main() { gl_Position = color + vec4(time); }",
			"uniform vec4 color;\nuniform float time;\nout vec4 o;\nvoid main() { o = color + vec4(time); }",
			"Fragment:1:14: uniform color is at offset 0 in the fragment shader, where the vertex shader has time; declare uniforms in the same order or use a shared push block",
		},
		// Case (d): vertex uses a uniform, fragment uses none.
		{
			"uniform float time;\nvoid main() { gl_Position = vec4(time); }",
			"out vec4 o;\nvoid main() { o = vec4(1); }",
			"Vertex:1:15: fixed-rule uniform time creates a push block in the vertex shader, but the fragment shader has none; use a shared push block",
		},
		// Fixed-rule uniform type mismatch across stages.
		{
			"uniform float k;\nvoid main() { gl_Position = vec4(k); }",
			"uniform int k;\nout vec4 o;\nvoid main() { o = vec4(float(k)); }",
			"Fragment:1:13: uniform k is float in the vertex shader and int in the fragment shader",
		},
		// Fixed-rule sampler in one stage only (with and without shared uniforms).
		{
			"void main() { gl_Position = vec4(0); }",
			"uniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, vec2(0.5)); }",
			"Fragment:1:19: fixed-rule sampler s creates a push block in the fragment shader, but the vertex shader has none; use a shared push block",
		},
		// Both use time; only the fragment declares s.
		{
			"uniform float time;\nvoid main() { gl_Position = vec4(time); }",
			"uniform float time;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, vec2(time)); }",
			"Fragment:2:19: sampler s is declared in the fragment shader but not in the vertex shader; declare it in both or use a shared push block",
		},
		// Both use time; the vertex declares s and the fragment t.
		{
			"uniform float time;\nuniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(time), 0.0); }",
			"uniform float time;\nuniform sampler2D t;\nout vec4 o;\nvoid main() { o = texture(t, vec2(time)); }",
			"Vertex:2:19: sampler s is declared in the vertex shader but not in the fragment shader; declare it in both or use a shared push block\nFragment:2:19: sampler t is declared in the fragment shader but not in the vertex shader; declare it in both or use a shared push block",
		},
		// Both use time and s; only the fragment also declares t.
		{
			"uniform float time;\nuniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(time), 0.0); }",
			"uniform float time;\nuniform sampler2D s;\nuniform sampler2D t;\nout vec4 o;\nvoid main() { o = texture(s, vec2(time)) + texture(t, vec2(time)); }",
			"Fragment:3:19: sampler t is declared in the fragment shader but not in the vertex shader; declare it in both or use a shared push block",
		},
		// A declared sampler takes a channel whether used or not: an unused t
		// ahead of s in the fragment moves s to channel 1.
		{
			"uniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(0), 0.0); }",
			"uniform sampler2D t;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, vec2(0.5)); }",
			"Fragment:1:19: sampler t is declared in the fragment shader but not in the vertex shader; declare it in both or use a shared push block",
		},
		// s and t declared in opposite orders: one message.
		{
			"uniform sampler2D s;\nuniform sampler2D t;\nvoid main() { gl_Position = textureLod(s, vec2(0), 0.0) + textureLod(t, vec2(0), 0.0); }",
			"uniform sampler2D t;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, vec2(0.5)) + texture(t, vec2(0.5)); }",
			"Fragment:1:19: sampler t is channel 0 in the fragment shader, where the vertex shader has s; declare samplers in the same order or use a shared push block",
		},
		// Both sample s: links.
		{
			"uniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(0), 0.0); }",
			"uniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, vec2(0.5)); }",
			"",
		},
		// The vertex samples s and the fragment declares it unused: links.
		{
			"uniform float time;\nuniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(time), 0.0); }",
			"uniform float time;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = vec4(time); }",
			"",
		},
		// Fixed-rule sampler type mismatch across stages.
		{
			"uniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(0), 0.0); }",
			"uniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = texture(s, vec3(0.5, 0.5, 0.0)); }",
			"Fragment:1:24: sampler s is sampler2D in the vertex shader and sampler2DArray in the fragment shader",
		},
		// Explicit push struct with the same name but different layout across stages.
		{
			"struct Data { float a; vec4 b; };\npush P { readonly Data* d; } p;\nvoid main() { gl_Position = p.d[0].b; }",
			"struct Data { vec4 b; float a; };\npush P { readonly Data* d; } p;\nout vec4 o;\nvoid main() { o = p.d[0].b; }",
			"Fragment:2:25: push block field d: struct Data has different layouts in the vertex and fragment shaders",
		},
	}
	for c in cases {
		got := pipeline_errors(c[0], c[1])
		if c[2] == "" {
			testing.expectf(t, got == "", "expected no errors, got %q", got)
		} else {
			testing.expectf(t, got == strings.concatenate({c[2], "\n"}, context.temp_allocator), "%q: got errors %q", c[2], got)
		}
	}
	// Prelude errors name the prelude; its macros apply to the source.
	got := pipeline_errors("void main() { gl_Position = vec4(0); }", "out vec4 c;\nvoid main() { c = vec4(1); }", vp = "uniform mat4 m;\nuniform nope q;")
	testing.expectf(t, strings.contains(got, "Vertex prelude:2:9: unknown type \"nope\""), "got %q", got)
	got = pipeline_errors("void main() { gl_Position = POS; }", "out vec4 c;\nvoid main() { c = vec4(1); }", vp = "#define POS vec4(0.0, 0.0, 0.0, 1.0)\n")
	testing.expectf(t, got == "", "got %q", got)

	// A single compile: the stage must be one the profile has.
	m, errs, ok := compile("half4 main(float2 p) { return half4(1); }", {stage = .Vertex})
	defer destroy(m)
	testing.expect(t, !ok && strings.contains(format_errors(errs, context.temp_allocator), "SkSL source can not be a vertex shader"))
	m2, errs2, ok2 := compile_glsl("out vec4 c;\nvoid main() { c = vec4(X); }", {prelude = "#define X 0.5\nuniform float unused;\n"})
	defer destroy(m2)
	testing.expectf(t, ok2 && len(m2.uniforms) == 0 && m2.block_size == 0, "%s", format_errors(errs2, context.temp_allocator))
}

// ---- the CPU's vertices and quads ---------------------------------------------------

@(private = "file")
CPU_VS :: `struct Cpu_Vertex { vec3 position; vec3 normal; vec2 uv; };
push Cpu_Vs_Push {
    readonly Cpu_Vertex* verts;
    mat4 mvp;
} p;
out vec2 vUv;
out vec3 vNormal;
flat out ivec2 id;
void main() {
    Cpu_Vertex v = p.verts[gl_VertexID];
    vUv = v.uv * 2.0;
    vNormal = v.normal;
    id = ivec2(7, -3);
    gl_Position = p.mvp * vec4(v.position, 1.0);
}`

@(private = "file")
CPU_FS :: `struct Cpu_Vertex { vec3 position; vec3 normal; vec2 uv; };
push Cpu_Vs_Push {
    readonly Cpu_Vertex* verts;
    mat4 mvp;
} p;
in vec2 vUv;
in vec3 vNormal;
out vec4 c;
void main() {
    if (vNormal.x > 0.9) discard;
    c = vec4(vUv.x, gl_FragCoord.y, dFdx(vUv.x), gl_FrontFacing ? 1.0 : 0.5);
}`

// The layer vertex shader hosts compile (testdata/layer.vert): pulls vertices
// from LayerPush via gl_VertexID, outputs uv at location 0, and maps target
// pixels (y down) to clip space.
@(test)
test_layer_vertex :: proc(t: ^testing.T) {
	LAYER_VERTEX_GLSL :: string(#load("testdata/layer.vert"))
	m, errs, ok := compile(LAYER_VERTEX_GLSL, {profile = .Glsl, stage = .Vertex})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect(t, len(m.stage_inputs) == 0)
	testing.expect(t, len(m.stage_outputs) == 1 && m.stage_outputs[0].location == 0)
	testing.expect_value(t, m.push.name, "LayerPush")
	Layer_Vertex :: struct {
		position, uv: [2]f32,
	}
	Layer_Push :: struct {
		verts: u64,
		size:  [2]f32,
	}
	verts := [2]Layer_Vertex{{{0, 0}, {0, 0}}, {{320, 180}, {1, 1}}}
	vptr, vspan := span_of(verts[:])
	push := Layer_Push{verts = vptr, size = {320, 180}}
	positions: [2][4]f32
	varyings := make([]f32, 2 * m.varying_floats, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	run_vertex(&m.program, slice.to_bytes([]Layer_Push{push}), 2, positions[:], varyings, &scratch, {spans = {vspan}})
	testing.expectf(t, positions == {{-1, 1, 0, 1}, {1, -1, 0, 1}}, "positions %v", positions)
	uv := varyings[m.varying_floats + m.stage_outputs[0].offset:][:2]
	testing.expectf(t, uv[0] == 1 && uv[1] == 1, "second vertex's uv %v", uv)
}

// o3d's interleaved vertex: stride 32.
@(private = "file")
Test_Vertex :: struct {
	position: [3]f32,
	normal:   [3]f32,
	uv:       [2]f32,
}

@(test)
test_run_vertex :: proc(t: ^testing.T) {
	p, errs, ok := compile_pipeline({vertex = CPU_VS, fragment = CPU_FS})
	defer destroy_pipeline(p)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	vm := p.vertex
	// A full batch and a partial one.
	N :: LANES + 3
	verts: [N]Test_Vertex
	for &v, i in verts {
		f := f32(i)
		v = {{f, f * 0.5, -f}, {0.1 * f, 0.2, 0.3}, {f * 0.01, 1 - f * 0.01}}
	}
	mvp := matrix[4, 4]f32{
		2, 0, 0, 1,
		0, 3, 0, -1,
		0, 0, 0.5, 0.25,
		0, 0, -1, 0,
	}
	Cpu_Vs_Push :: struct {
		verts: u64,
		_pad:  u64,
		mvp:   [16]f32,
	}
	vptr, vspan := span_of(verts[:])
	push := Cpu_Vs_Push{verts = vptr, mvp = transmute([16]f32)mvp}
	positions: [N][4]f32
	record := vm.varying_floats
	varyings := make([]f32, N * record, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	run_vertex(&vm.program, slice.to_bytes([]Cpu_Vs_Push{push}), N, positions[:], varyings, &scratch, {spans = {vspan}})
	offsets: map[string]int
	defer delete(offsets)
	for o in vm.stage_outputs {
		offsets[o.name] = o.offset
	}
	testing.expect_value(t, record, 2 + 3 + 2)
	for v, i in verts {
		want := mvp * [4]f32{v.position.x, v.position.y, v.position.z, 1}
		near(t, positions[i], want)
		r := varyings[i * record:]
		near(t, {r[offsets["vUv"]], r[offsets["vUv"] + 1], 0, 0}, {v.uv.x * 2, v.uv.y * 2, 0, 0})
		near(t, {r[offsets["vNormal"]], r[offsets["vNormal"] + 1], r[offsets["vNormal"] + 2], 0}, {v.normal.x, v.normal.y, v.normal.z, 0})
		// Integers travel as their bits.
		testing.expect_value(t, transmute([2]i32)[2]f32{r[offsets["id"]], r[offsets["id"] + 1]}, [2]i32{7, -3})
	}
	// The fragment stage reads the vertex shader's record.
	testing.expect_value(t, p.fragment.varying_floats, record)
	for fin in p.fragment.stage_inputs {
		testing.expect_value(t, fin.offset, offsets[fin.name])
	}
}

@(test)
test_run_fragment :: proc(t: ^testing.T) {
	p, errs, ok := compile_pipeline({vertex = CPU_VS, fragment = CPU_FS})
	defer destroy_pipeline(p)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	fm := p.fragment
	// A row of quads crossing a batch, alternately facing.
	Q :: LANES / 4 + 1
	record := fm.varying_floats
	origin: [Q][2]i32
	facing: [Q]bool
	helpers: [Q]Quad_Lanes
	varyings := make([]f32, record * Q * 4, context.temp_allocator)
	uv_off, n_off := -1, -1
	for fin in fm.stage_inputs {
		if fin.name == "vUv" {uv_off = fin.offset}
		if fin.name == "vNormal" {n_off = fin.offset}
	}
	for q in 0 ..< Q {
		origin[q] = {i32(q * 2), 4}
		facing[q] = q % 2 == 0
		for i in 0 ..< 4 {
			j := q * 4 + i
			x := f32(q * 2 + (i & 1))
			varyings[uv_off * Q * 4 + j] = x * 0.25             // dFdx = 0.25
			varyings[(uv_off + 1) * Q * 4 + j] = 0.5
			varyings[n_off * Q * 4 + j] = 0.95 if j == 6 else 0 // lane 2 of quad 1 discards
		}
	}
	helpers[3] = {3}
	out: [Q * 4][4]f32
	shaded: [Q]Quad_Lanes
	scratch: Scratch
	defer scratch_destroy(&scratch)
	block := alloc_block(max(fm.block_size, 16))
	targets := [1][][4]f32{out[:]}
	run_fragment(&fm.program, block, {count = Q, origin = origin[:], front_facing = facing[:], helpers = helpers[:], varyings = varyings}, targets[:], shaded[:], &scratch)
	for q in 0 ..< Q {
		want_lanes := Quad_Lanes{0, 1, 2, 3}
		if q == 1 {want_lanes -= {2}}
		if q == 3 {want_lanes -= {3}}
		testing.expectf(t, shaded[q] == want_lanes, "quad %d shaded %v", q, shaded[q])
		for i in 0 ..< 4 {
			if i not_in shaded[q] {
				continue
			}
			x := f32(q * 2 + (i & 1))
			y := f32(4 + (i >> 1)) + 0.5
			near(t, out[q * 4 + i], {x * 0.25, y, 0.25, 1 if q % 2 == 0 else 0.5})
		}
	}
}

// A layer shaded in regions, starting on odd pixels or before the layer
// and running past it, is the layer shaded whole: the quads (and so the
// derivatives) stay the layer's, and each region writes only its pixels.
@(test)
test_run_regions :: proc(t: ^testing.T) {
	m, errs, ok := compile_shadertoy("void mainImage(out vec4 c, in vec2 f) { float v = f.x * f.x + f.y * f.y; c = vec4(dFdx(v), -dFdy(v), 0.0, 1.0) / 64.0; }")
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	W, H :: 16, 16
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {W, H, 1}})
	whole := make([][4]f32, W * H, context.temp_allocator)
	run_f32_fixed(m, block, W, H, whole)
	parts := make([][4]f32, W * H, context.temp_allocator)
	UNSET :: [4]f32{-1, -1, -1, -1}
	for &px in parts {
		px = UNSET
	}
	run_f32_fixed(m, block, W, H, parts, opts = {x = 3, y = 5, w = 9, h = 7})
	for y in 0 ..< H {
		for x in 0 ..< W {
			want := whole[y * W + x] if x >= 3 && x < 12 && y >= 5 && y < 12 else UNSET
			if parts[y * W + x] != want {
				testing.expectf(t, false, "region at (3, 5): pixel (%d, %d) is %v, want %v", x, y, parts[y * W + x], want)
				return
			}
		}
	}
	regions := [?]Run_Options{{x = -3, y = -1, w = W + 6, h = 6}, {x = -1, y = 5, w = 4, h = 7}, {x = 12, y = 5, w = 9, h = 7}, {x = 0, y = 12, w = W, h = 9}}
	for r in regions {
		run_f32_fixed(m, block, W, H, parts, opts = r)
	}
	for i in 0 ..< W * H {
		if parts[i] != whole[i] {
			testing.expectf(t, false, "pixel (%d, %d) is %v in regions, %v whole", i % W, i / W, parts[i], whole[i])
			return
		}
	}
}

// What follows from uniforms and constants alone runs once per run, before
// the batches (code[:init_len]), and gives what it gave in place, inside a
// loop or a branch. A variable written later, here through a dynamic index
// whose element changes between batches, keeps registers of its own, so no
// batch reads another's stores.
@(test)
test_uniform_hoisting :: proc(t: ^testing.T) {
	src := `
uniform float uT;
float2x2 rot(float a) { float c = cos(a), s = sin(a); return float2x2(c, s, -s, c); }
half4 main(float2 p) {
    float2 q = float2(1.0, 0.0);
    float acc = 0.0;
    for (int i = 0; i < 3; i++) {
        q = rot(uT) * q;
        acc += q.x;
    }
    if (p.x > 9.0) {
        acc += sin(uT * 2.0);
    }
    float2 v = float2(uT, uT + 1.0);
    v[int(p.x) / 8] = 0.0;
    float w = uT * 2.0;
    if (p.x > 9.0) {
        w += 1.0;
    }
    return half4(acc, v.x + 10.0 * v.y, w, q.y);
}`
	m, errs, ok := compile(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	trig :: proc(in_: Instr) -> bool {
		return in_.op == .F_Fn1 && (Builtin(in_.k) == .Sin || Builtin(in_.k) == .Cos)
	}
	early, late := 0, 0
	for in_, i in m.program.code {
		if trig(in_) {
			if i < m.program.init_len {
				early += 1
			} else {
				late += 1
			}
		}
	}
	testing.expectf(t, early == 3 && late == 0, "sin and cos: %d run once, %d per batch", early, late)
	W, H :: 16, 16
	T :: 0.7
	block := alloc_block(m.block_size)
	write_builtins(block, {resolution = {W, H, 1}})
	set_uniform(m, block, "uT", {T})
	out := make([][4]f32, W * H, context.temp_allocator)
	run_f32_fixed(m, block, W, H, out)
	for y in 0 ..< H {
		for x in 0 ..< W {
			acc := math.cos(f32(T)) + math.cos(f32(2 * T)) + math.cos(f32(3 * T))
			w := f32(2 * T)
			if x >= 9 {
				acc += math.sin(f32(2 * T))
				w += 1
			}
			v := f32(10 * (T + 1)) if x < 8 else f32(T)
			want := [4]f32{acc, v, w, math.sin(f32(3 * T))}
			got := out[y * W + x]
			for k in 0 ..< 4 {
				if abs(got[k] - want[k]) > 1e-5 {
					testing.expectf(t, false, "pixel (%d, %d): got %v, want %v", x, y, got, want)
					return
				}
			}
		}
	}
	// textureSize of a sampler reads only the run's channel sizes, so it
	// runs once too.
	sm, serrs, sok := compile_glsl("#version 300 es\nprecision highp float;\nuniform sampler2D tex;\nout vec4 c;\nvoid main() { c = vec4(vec2(textureSize(tex, 0)) / 64.0, 0.0, 1.0); }")
	defer destroy(sm)
	if !testing.expectf(t, sok, "%s", format_errors(serrs, context.temp_allocator)) {
		return
	}
	sized := false
	for in_ in sm.program.code[:sm.program.init_len] {
		sized ||= in_.op == .Texture_Size
	}
	testing.expect(t, sized)
	sblock := alloc_block(sm.block_size)
	write_builtins(sblock, {resolution = {4, 2, 1}})
	px := make([][4]f32, 8, context.temp_allocator)
	sizes := [][3]i32{{32, 16, 1}}
	run_f32_fixed(sm, sblock, 4, 2, px, uv_channels_from_sizes(sizes))
	testing.expectf(t, px[7] == {0.5, 0.25, 0, 1}, "got %v", px[7])
}

// Shading a layer's pixels as quads, with uv supplied as a varying, gives
// what the layer runner gives, bit for bit; and so do threads sharing the
// program, each with its own scratch.
@(test)
test_run_fragment_matches_layer :: proc(t: ^testing.T) {
	src, _ := os.read_entire_file("testdata/fragment.frag", context.temp_allocator)
	m, errs, ok := compile_glsl(string(src))
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	W, H :: 16, 8
	textures := [1]Channel_Image{make_uv_channel(W, H, 0)}
	block := alloc_block(m.block_size)
	set_uniform(m, block, "uSpeed", {0.5})
	want := make([][4]f32, W * H, context.temp_allocator)
	for &p in want {p = {-1, -1, -1, -1}}
	run_f32_fixed(m, block, W, H, want, textures[:])

	Q :: (W / 2) * (H / 2)
	origin := make([][2]i32, Q, context.temp_allocator)
	varyings := make([]f32, 2 * Q * 4, context.temp_allocator)
	for q in 0 ..< Q {
		origin[q] = {i32(q % (W / 2) * 2), i32(q / (W / 2) * 2)}
		for i in 0 ..< 4 {
			x, y := origin[q].x + i32(i & 1), origin[q].y + i32(i >> 1)
			varyings[0 * Q * 4 + q * 4 + i] = (f32(x) + 0.5) / W
			varyings[1 * Q * 4 + q * 4 + i] = (f32(y) + 0.5) / H
		}
	}
	quads := Fragment_Quads{count = Q, origin = origin, varyings = varyings}
	shade :: proc(m: ^Module, block: []u8, quads: Fragment_Quads, textures: []Channel_Image, out: [][4]f32, shaded: []Quad_Lanes) {
		scratch: Scratch
		defer scratch_destroy(&scratch)
		targets := [1][][4]f32{out}
		run_fragment_fixed(m, block, quads, targets[:], shaded, &scratch, textures)
	}
	compare :: proc(t: ^testing.T, quads: Fragment_Quads, want, out: [][4]f32, shaded: []Quad_Lanes) {
		for q in 0 ..< quads.count {
			for i in 0 ..< 4 {
				x, y := int(quads.origin[q].x) + (i & 1), int(quads.origin[q].y) + (i >> 1)
				w := want[y * W + x]
				if i in shaded[q] {
					testing.expectf(t, transmute([4]u32)out[q * 4 + i] == transmute([4]u32)w, "(%d, %d): %v, layer %v", x, y, out[q * 4 + i], w)
				} else {
					testing.expectf(t, w == {-1, -1, -1, -1}, "(%d, %d) discarded on quads only", x, y)
				}
			}
		}
	}
	out := make([][4]f32, Q * 4, context.temp_allocator)
	shaded := make([]Quad_Lanes, Q, context.temp_allocator)
	shade(m, block, quads, textures[:], out, shaded)
	compare(t, quads, want, out, shaded)

	// Four threads on one program, each with its own scratch.
	Job :: struct {
		m:        ^Module,
		block:    []u8,
		quads:    Fragment_Quads,
		textures: []Channel_Image,
		out:      [][4]f32,
		shaded:   []Quad_Lanes,
	}
	jobs: [4]Job
	threads: [4]^thread.Thread
	for &j, n in jobs {
		j = {m, block, quads, textures[:], make([][4]f32, Q * 4, context.temp_allocator), make([]Quad_Lanes, Q, context.temp_allocator)}
		threads[n] = thread.create_and_start_with_data(&j, proc(data: rawptr) {
			j := (^Job)(data)
			for _ in 0 ..< 50 {
				shade(j.m, j.block, j.quads, j.textures, j.out, j.shaded)
			}
		})
	}
	for th in threads {
		thread.join(th)
		thread.destroy(th)
	}
	for j in jobs {
		compare(t, quads, want, j.out, j.shaded)
	}
}

// ---- dialect-neutral pass graphs ----------------------------------------------------

// Two SkSL passes, rendered as a host would: pass 0 into a float target,
// pass 1 reading it through its child (channel 0) as this frame's output.
@(test)
test_make_program_sksl :: proc(t: ^testing.T) {
	m0, e0, ok0 := compile("half4 main(float2 p) { return half4(p.x / 8.0, p.y / 4.0, 0.25, 1.0); }")
	m1, e1, ok1 := compile("uniform shader prev;\nhalf4 main(float2 p) { half4 c = prev.eval(p); return half4(c.g, c.r, c.b * 2.0, 1.0); }")
	testing.expectf(t, ok0 && ok1, "%s%s", format_errors(e0, context.temp_allocator), format_errors(e1, context.temp_allocator))
	g, errs, ok := make_program({{module = m0, name = "first"}, {module = m1, name = "second", channels = {0 = {.Buffer, 0}}}})
	defer destroy_program(g)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, g.output, 1)
	testing.expect_value(t, len(g.edges), 1)
	testing.expect(t, g.edges[0] == Edge{1, 0, .Buffer, 0})
	testing.expect_value(t, g.passes[1].name, "second")
	testing.expect_value(t, g.index[.Image], -1)

	W, H :: 8, 4
	first := make([][4]f32, W * H, context.temp_allocator)
	for p in g.passes {
		block := alloc_block(p.module.block_size)
		write_builtins(p.module, block, {resolution = {W, H, 1}, channel_resolution = {{W, H, 1}, {}, {}, {}}})
		if p.name == "first" {
			run_f32_fixed(p.module, block, W, H, first)
			continue
		}
		out := make([][4]f32, W * H, context.temp_allocator)
		// The channel reads the first pass's target, nearest texel.
		textures := [1]Channel_Image{{format = .F32, data = slice.reinterpret([]f32, first), width = W, height = H, components = 4, filter = .Nearest}}
		run_f32_fixed(p.module, block, W, H, out, textures[:])
		for y in 0 ..< H {
			for x in 0 ..< W {
				c := first[y * W + x]
				near(t, out[y * W + x], {c.g, c.r, c.b * 2, 1})
			}
		}
	}
}

// Feedback: a pass reading its own previous frame, and an earlier pass's
// previous frame (what Shadertoy's order rule can't say).
@(test)
test_make_program_feedback :: proc(t: ^testing.T) {
	SRC :: "uniform shader a;\nuniform shader b;\nhalf4 main(float2 p) { return a.eval(p) * 0.5 + b.eval(p) * 0.5; }"
	m0, _, _ := compile("half4 main(float2 p) { return half4(1); }")
	m1, _, _ := compile(SRC)
	g, errs, ok := make_program({{module = m0}, {module = m1, channels = {0 = {.Previous, 1}, 1 = {.Previous, 0}}}})
	defer destroy_program(g)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(g.edges), 2)
	testing.expect(t, g.edges[0] == Edge{1, 0, .Previous, 1} && g.edges[1] == Edge{1, 1, .Previous, 0})
}

// SkSL, GLSL and an unclamped Shadertoy pass in one graph; write_builtins
// with the module writes the inputs only where the block has them.
@(test)
test_make_program_mixed :: proc(t: ^testing.T) {
	sk, _, ok0 := compile("uniform float gain;\nhalf4 main(float2 p) { return half4(gain); }")
	gl, _, ok1 := compile_glsl("in vec2 uv;\nout vec4 c;\nuniform float gain;\nuniform sampler2D src;\nvoid main() { c = texture(src, uv) * gain; }")
	st, _, ok2 := compile_shadertoy("void mainImage(out vec4 c, in vec2 p) { c = vec4(3.0, 2.0, 1.0, 0.5); }", {unclamped = true})
	testing.expect(t, ok0 && ok1 && ok2)
	testing.expect(t, sk.profile == .Sksl && gl.profile == .Glsl && st.profile == .Shadertoy)
	g, errs, ok := make_program({{module = st}, {module = sk}, {module = gl, channels = {0 = {.Buffer, 0}}}}, output = 2)
	defer destroy_program(g)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	// The GLSL block is its own uniforms from offset 0: write_builtins
	// leaves it alone.
	off, _, found := uniform_offset(gl, "gain")
	testing.expect(t, found && off == 0)
	block := alloc_block(gl.block_size)
	set_uniform(gl, block, "gain", {0.75})
	write_builtins(gl, block, {resolution = {9, 9, 1}, time = 5})
	write_input(gl, block, .Time, {7})
	testing.expect_value(t, (^f32)(&block[0])^, 0.75)
	// The SkSL block has the inputs ahead of its uniforms.
	sblock := alloc_block(sk.block_size)
	write_builtins(sk, sblock, {resolution = {9, 9, 1}})
	testing.expect_value(t, (^f32)(&sblock[OFFSET_RESOLUTION])^, 9)
	// Unclamped Shadertoy keeps mainImage's colour as it is.
	sblock2 := alloc_block(st.block_size)
	write_builtins(st, sblock2, {resolution = {4, 2, 1}})
	px := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(st, sblock2, 4, 2, px)
	near(t, px[0], {3, 2, 1, 0.5})
}

@(test)
test_make_program_errors :: proc(t: ^testing.T) {
	sampling :: proc() -> ^Module {
		m, _, _ := compile("uniform shader s;\nhalf4 main(float2 p) { return s.eval(p); }")
		return m
	}
	plain :: proc() -> ^Module {
		m, _, _ := compile("half4 main(float2 p) { return half4(1); }")
		return m
	}
	program_errors :: proc(passes: []Pass_Spec, output := -1) -> string {
		g, errs, ok := make_program(passes, output)
		defer destroy_program(g) // the graph owns the modules, also on failure
		return "" if ok else strings.clone(format_errors(errs, context.temp_allocator), context.temp_allocator)
	}
	got := program_errors({{module = sampling(), name = "blur", channels = {0 = {.Buffer, 0}}}})
	testing.expectf(t, strings.contains(got, "blur's channel 0 reads pass 0, which does not run before it"), "got %q", got)
	got = program_errors({{module = plain()}, {module = sampling(), channels = {0 = {.Previous, 5}}}})
	testing.expectf(t, strings.contains(got, "pass 1's channel 0 reads pass 5, which does not exist"), "got %q", got)
	got = program_errors({{module = plain()}}, output = 3)
	testing.expectf(t, strings.contains(got, "the output pass 3 is not one of the 1 passes"), "got %q", got)
	many: [PASS_MAX + 1]Pass_Spec
	for &p in many {
		p.module = plain()
	}
	got = program_errors(many[:])
	testing.expectf(t, strings.contains(got, "a program has 1 to 8 passes, not 9"), "got %q", got)
}

@(test)
test_audit_regressions :: proc(t: ^testing.T) {
	// 1. Nested composite constructors where the inner argument emits a
	// trailing Gather/Mov for its first component after placing later ones.
	near(t, eval(t, "float a = 2.0, b = 5.0; fragColor = float4(float2(b, a + 1.0), 7.0, 9.0);"), {5, 3, 7, 9})
	near(t, eval(t, "float a = 4.0; fragColor = float4(pair(a), 7.0, 9.0);", prelude = `
float2 pair(float x) { return float2(x, x + 1.0); }
`), {4, 5, 7, 9})
	near(t, eval(t, "float a = 2.0, b = 6.0; Outer o = Outer(Inner(b, a + 3.0), 8.0); fragColor = float4(o.p.x, o.p.y, o.z, 1.0);", prelude = `
struct Inner { float x; float y; };
struct Outer { Inner p; float z; };
`), {6, 5, 8, 1})

	// 2. Unused uniform arrays in GLSL profile must not emit broken MSL helpers.
	{
		m, errs, ok := compile_glsl("uniform vec4 unused_v[4];\nuniform mat4 unused_m[2];\nout vec4 c;\nvoid main() { c = vec4(1.0); }")
		defer destroy(m)
		testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
		testing.expect(t, !strings.contains(m.msl, "unused_v") && !strings.contains(m.msl, "unused_m"))
		if have_spirv_val() {
			expect_valid_spirv(t, "unused_uniform_arrays", m.spirv)
		}
	}

	// 3. Preprocessor: token pasting with empty left/middle arguments,
	// leading ## error, multiline comments inside #define, and backslash-newline before '('.
	{
		got, errs := pp_text("#define P(a, b) x + a ## b\n#define P3(a, b, c) x + a ## b ## c\nP(, y) P3(, , z) P3(, y, z) P3(y, , z)")
		testing.expectf(t, got == "x + y x + z x + yz x + yz" && errs == "", "got %q, errs %q", got, errs)
		got, errs = pp_text("#define FOO /*\n*/ 123\n#define FN\\\n(x) ((x) + FOO)\nFN(4)")
		testing.expectf(t, got == "( ( 4 ) + 123 )" && errs == "", "got %q, errs %q", got, errs)
		bad_m, _, bad_ok := compile_shadertoy("#define F(x) ## x\nvoid mainImage(out vec4 c, in vec2 p) { float y = F(1.0); c = vec4(y); }")
		defer destroy(bad_m)
		testing.expect(t, !bad_ok)
	}

	// 4. Non-void functions that fall off the end without returning:
	// deterministic zero in CPU VM (even with dirty scratch), valid SPIR-V and MSL.
	{
		src := `
float empty_fn(float x) { float y = x + 1.0; }
float partial_fn(float x) { if (x > 10.0) return 9.0; }
half4 main(float2 p) {
    return half4(empty_fn(p.x), partial_fn(p.x), partial_fn(20.0), 1.0);
}`
		m, errs, ok := compile(src)
		defer destroy(m)
		testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
		if ok {
			testing.expect(t, strings.contains(m.msl, "return {};"))
			if have_spirv_val() {
				expect_valid_spirv(t, "non_void_falloff", m.spirv)
			}
			scratch := temp_scratch()
			resize(&scratch.regs, max(m.program.num_slots, 16))
			for &r in scratch.regs {
				r = ~u32(0)
			}
			block := alloc_block(m.block_size)
			write_builtins(block, {resolution = {4, 2, 1}})
			out := make([][4]f32, 8, context.temp_allocator)
			fp: Fixed_Push
			push, ro := fixed_push(&fp, m, block)
			run_f32(&m.program, push, 4, 2, out, scratch, ro)
			near(t, out[0], {0, 0, 9, 1})
		}
	}

	// 5. SPIR-V structured CFG: loops with unconditional break/return and
	// short-circuit step/condition, and switch fallthrough with declarations.
	{
		src := `#version 300 es
precision highp float;
uniform int uSel;
out vec4 c;
float early_do(bool a, bool b) {
    do {
        return 2.0;
    } while (a && b);
}
void main() {
    float v = early_do(true, false);
    for (int i = 0; i < 4; i += (uSel > 0 && v > 0.0 ? 1 : 2)) {
        v += 1.0;
        break;
    }
    switch (uSel) {
    case 0:
        int x = 3;
        v += float(x);
    case 1:
        int y = 4;
        v += float(y);
        break;
    default:
        v = -1.0;
        break;
    }
    c = vec4(v, 0.0, 0.0, 1.0);
}`
		m, errs, ok := compile_glsl(src)
		defer destroy(m)
		testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
		if ok {
			if have_spirv_val() {
				expect_valid_spirv(t, "loop_and_switch_cfg", m.spirv)
			}
			block := alloc_block(m.block_size)
			set_uniform(m, block, "uSel", {0})
			out := make([][4]f32, 4, context.temp_allocator)
			run_f32_fixed(m, block, 2, 2, out)
			near(t, out[0], {10, 0, 0, 1})
		}
	}

	// 6. Copy-in / copy-out for out/inout parameters in MSL and VM: swizzles,
	// aliased arguments, an index evaluated once and before the call (a side
	// effect; a global the callee changes), an unwritten out.
	{
		src := `
float g = 3.0;
int k = 0;
float swap_add(inout float2 v, inout float a, out float b) {
    v = v.yx + float2(1.0, 2.0);
    a += g;
    return b + a;
}
void bump_elem(inout float x) {
    k = 1;
    x += 10.0;
}
void unwritten(out float y) {
}
half4 main(float2 p) {
    float4 q = float4(1.0, 2.0, 3.0, 4.0);
    float x = 5.0;
    float r = swap_add(q.zw, x, x);
    float a[2];
    a[0] = 1.0;
    a[1] = 2.0;
    int i = 0;
    bump_elem(a[i++]);
    k = 0;
    bump_elem(a[k]);
    float z = 7.0;
    unwritten(z);
    return half4(a[0] + float(i), a[1], z, r);
}`
		m, errs, ok := compile(src)
		defer destroy(m)
		testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator))
		if ok {
			testing.expect(t, strings.contains(m.msl, "(ok_q.zw = _t0)"))
			testing.expect(t, strings.count(m.msl, "ok_i++") == 1)
			testing.expect(t, strings.contains(m.msl, "((_t6 = g.ok_k), (_t7 = ok_a[_t6]), ok_bump_elem(_t7, u, g), (ok_a[_t6] = _t7))"))
			testing.expect(t, strings.contains(m.msl, "(_t8 = float{}), ok_unwritten(_t8"))
			if have_spirv_val() {
				expect_valid_spirv(t, "copy_in_out_swizzle", m.spirv)
			}
			block := alloc_block(m.block_size)
			write_builtins(block, {resolution = {4, 2, 1}})
			out := make([][4]f32, 8, context.temp_allocator)
			run_f32_fixed(m, block, 4, 2, out)
			near(t, out[0], {22, 2, 0, 8})
		}
	}

	// 7. set_uniform array index bounds checking.
	{
		m, _, ok := compile("uniform float uScalar;\nuniform float2 uArr[2];\nhalf4 main(float2 p) { return half4(uScalar + uArr[0].x); }")
		defer destroy(m)
		testing.expect(t, ok)
		block := alloc_block(m.block_size)
		testing.expect(t, set_uniform(m, block, "uScalar", {1}, 0))
		testing.expect(t, !set_uniform(m, block, "uScalar", {1}, 1))
		testing.expect(t, !set_uniform(m, block, "uScalar", {1}, -1))
		testing.expect(t, set_uniform(m, block, "uArr", {1, 2}, 1))
		testing.expect(t, !set_uniform(m, block, "uArr", {1, 2}, 2))
		testing.expect(t, !set_uniform(m, block, "uArr", {1, 2}, -1))
	}
}

// ---- storage buffers, gl_VertexID, array textures, textureGrad ---------------------

// Read-only storage buffers: struct elements at their std430 offsets, a
// per-lane loop whose trip count is a buffer word, a read from a helper,
// a uniform index, and reads past the host's words (0).
@(test)
test_storage_buffers :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
struct Row { vec4 color; vec3 probe; float w; ivec2 m; };
push BufPush {
    readonly Row* rows;
    readonly uint* words;
    int uPick;
} p;
out vec4 o;
uint word(uint i) { return p.words[i]; }
void main() {
    int i = int(gl_FragCoord.x);
    Row r = p.rows[i];
    uint sum = 0u;
    for (uint k = 0u; k < word(uint(i)); k++) {
        sum += p.words[8u + k];
    }
    o = vec4(r.color.x + r.probe.z, float(r.m.y), float(sum), p.rows[p.uPick].w + float(p.words[1000]) + float(p.rows[-i - 1].m.x));
}`
	m, errs, ok := compile_glsl(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(m.push.fields), 3)
	testing.expect_value(t, m.structs[0].size, 40)
	testing.expect(t, strings.contains(m.msl, "const device uint*"))
	if have_spirv_val() {
		expect_valid_spirv(t, "test_storage_buffers", m.spirv)
	}
	Row_Rec :: struct {
		color: [4]f32,
		probe: [3]f32,
		w:     f32,
		m:     [2]i32,
	}
	#assert(size_of(Row_Rec) == 40)
	ROWS :: 4
	rows := make([]Row_Rec, ROWS, context.temp_allocator)
	for i in 0 ..< ROWS {
		rows[i] = {
			color = {f32(10 * i), f32(10 * i + 1), f32(10 * i + 2), f32(10 * i + 3)},
			probe = {f32(100 + i), f32(100 + i), f32(100 + i)},
			w     = 0.5 * f32(i),
			m     = {i32(-i), i32(-2 * i)},
		}
	}
	words := make([]u32, 16, context.temp_allocator)
	for i in 0 ..< 4 {
		words[i] = u32(i)
		words[8 + i] = 1 << uint(i)
	}
	Buf_Push :: struct {
		rows:  u64,
		words: u64,
		uPick: i32,
	}
	rptr, rspan := span_of(rows)
	wptr, wspan := span_of(words)
	push := Buf_Push{rows = rptr, words = wptr, uPick = 2}
	spans := [?]Gpu_Span{rspan, wspan}
	out := make([][4]f32, 4, context.temp_allocator)
	run_f32(&m.program, slice.to_bytes([]Buf_Push{push}), 4, 1, out, temp_scratch(), {spans = spans[:]})
	sums := [4]f32{0, 1, 3, 7}
	for i in 0 ..< 4 {
		near(t, out[i], {f32(11 * i + 100), f32(-2 * i), sums[i], 1})
	}
	// No spans bound: every read is 0.
	run_f32(&m.program, slice.to_bytes([]Buf_Push{push}), 4, 1, out, temp_scratch())
	for i in 0 ..< 4 {
		near(t, out[i], {0, 0, 0, 0})
	}

	cases := [?][2]string {
		{"readonly buffer B { uint w[]; } b;\nvoid main() {}", "buffer declarations are not supported under the oplat layout"},
		{"push B { uint* w; } b;\nvoid main() {}", "push block pointer field w must be declared readonly"},
		{"push B { readonly mat2x3* w; } b;\nvoid main() {}", "push block pointer field w can not point to mat2x3"},
		{"push B { readonly bool* w; } b;\nvoid main() {}", "push block pointer field w can not point to bool"},
		{"push B { readonly uint* w; } b;\nout vec4 c;\nvoid main() { b.w[0] = 1u; }", "is read-only"},
		{"push B { readonly uint* w; } b;\nout vec4 c;\nvoid main() { uint x = b.w; }", "b.w is a buffer: read an element, b.w[i]"},
		{"push B { readonly uint* w; } b;\nout vec4 c;\nvoid main() { uint x = b.w[-1]; }", "out of range"},
	}
	for c in cases {
		em, eerrs, eok := compile_glsl(c[0])
		got := "" if eok else format_errors(eerrs, context.temp_allocator)
		destroy(em)
		testing.expectf(t, strings.contains(got, c[1]), "%q: got errors %q", c[1], got)
	}
	// SkSL and Shadertoy have no push blocks.
	testing.expect(t, errors_of("push B { readonly uint* w; } b;\nhalf4 main(float2 p) { return half4(1); }") != "")
	sm, _, sok := compile_shadertoy("push B { readonly uint* w; } b;\nvoid mainImage(out vec4 o, in vec2 p) { o = vec4(1); }")
	destroy(sm)
	testing.expect(t, !sok)
}

// gl_VertexID counts from Run_Options.first_vertex, as a draw's first
// vertex counts on the GPU, and indexes a buffer of morph deltas.
@(test)
test_vertex_id :: proc(t: ^testing.T) {
	vs := `#version 310 es
struct Delta { vec4 position; vec4 normal; };
push MorphPush {
    readonly vec3* positions;
    readonly Delta* d;
    int uBase;
} p;
out vec4 n;
flat out int vid;
void main() {
    vec3 position = p.positions[gl_VertexID - p.uBase];
    Delta d = p.d[p.uBase + gl_VertexID];
    n = d.normal;
    vid = gl_VertexID;
    gl_Position = vec4(position, 1.0) + d.position;
}`
	m, errs, ok := compile_glsl(vs, {stage = .Vertex})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(m.stage_inputs), 0)
	for want in ([]string{"uint oksl_vertex_id [[vertex_id]]", "g.in_gl_VertexID = int(oksl_vertex_id);"}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_vertex_id", m.spirv)
	}
	// A full batch and a partial one; the deltas end before the last
	// vertices, which read 0.
	N :: LANES + 3
	FIRST, BASE, DELTAS :: 5, 2, LANES + 4
	pos := make([][3]f32, FIRST + N, context.temp_allocator)
	for i in 0 ..< N {
		pos[FIRST - BASE + i] = {f32(i), 0, 0}
	}
	deltas := make([]u32, DELTAS * 8, context.temp_allocator)
	for i in 0 ..< DELTAS {
		for k in 0 ..< 8 {deltas[i * 8 + k] = transmute(u32)f32(1000 * i + k)}
	}
	Morph_Push :: struct {
		positions: u64,
		d:         u64,
		uBase:     i32,
	}
	pptr, pspan := span_of(pos)
	dptr, dspan := span_of(deltas)
	push := Morph_Push{positions = pptr, d = dptr, uBase = BASE}
	spans := [?]Gpu_Span{pspan, dspan}
	positions := make([][4]f32, N, context.temp_allocator)
	record := m.varying_floats
	vary := make([]f32, N * record, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	run_vertex(&m.program, slice.to_bytes([]Morph_Push{push}), N, positions, vary, &scratch, {spans = spans[:], first_vertex = FIRST})
	offsets: map[string]int
	defer delete(offsets)
	for o in m.stage_outputs {
		offsets[o.name] = o.offset
	}
	for i in 0 ..< N {
		d := BASE + FIRST + i
		delta := [4]f32{f32(1000 * d), f32(1000 * d + 1), f32(1000 * d + 2), f32(1000 * d + 3)} if d < DELTAS else {}
		near(t, positions[i], [4]f32{f32(i), 0, 0, 1} + delta)
		r := vary[i * record:]
		testing.expect_value(t, transmute(i32)r[offsets["vid"]], i32(FIRST + i))
		normal := [4]f32{f32(1000 * d + 4), f32(1000 * d + 5), f32(1000 * d + 6), f32(1000 * d + 7)} if d < DELTAS else {}
		near(t, {r[offsets["n"]], r[offsets["n"] + 1], r[offsets["n"] + 2], r[offsets["n"] + 3]}, normal)
	}
	// Vertex shaders only.
	fm, ferrs, fok := compile_glsl("out vec4 c;\nvoid main() { c = vec4(float(gl_VertexID)); }")
	defer destroy(fm)
	testing.expect(t, !fok && strings.contains(format_errors(ferrs, context.temp_allocator), "gl_VertexID"))
}

// gl_InstanceID counts from Run_Options.instance across full and partial
// vertex batches, matches SPIR-V/MSL encodings, and rejects non-vertex stages.
@(test)
test_instance_id :: proc(t: ^testing.T) {
	vs := `#version 310 es
struct Inst { vec4 offset; vec4 color; };
push InstPush {
    readonly vec3* positions;
    readonly Inst* insts;
    int uBase;
} ub;
out vec4 vcol;
flat out int iid;
flat out int vid;
void main() {
    vec3 position = ub.positions[gl_VertexID - 4];
    Inst d = ub.insts[ub.uBase + gl_InstanceID];
    vcol = d.color + vec4(float(gl_VertexID) * 0.01);
    iid = gl_InstanceID;
    vid = gl_VertexID;
    gl_Position = vec4(position, 1.0) + d.offset;
}`
	m, errs, ok := compile_glsl(vs, {stage = .Vertex})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, len(m.stage_inputs), 0)
	for want in ([]string{"uint oksl_instance_id [[instance_id]]", "g.in_gl_InstanceID = int(oksl_instance_id);", "uint oksl_vertex_id [[vertex_id]]"}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_instance_id", m.spirv)
	}

	// Full batch + partial tail batch so uniform-splat of gl_InstanceID is exercised.
	N :: LANES + 3
	FIRST_V, BASE, INSTS :: 4, 2, 8
	pos := make([][3]f32, N, context.temp_allocator)
	for &p, i in pos {
		p = {f32(i), 0.5, 0}
	}
	inst_buf := make([]u32, INSTS * 8, context.temp_allocator)
	for i in 0 ..< INSTS {
		for k in 0 ..< 8 {
			inst_buf[i * 8 + k] = transmute(u32)f32(100 * i + k)
		}
	}
	Inst_Push :: struct {
		positions: u64,
		insts:     u64,
		uBase:     i32,
	}
	pptr, pspan := span_of(pos)
	iptr, ispan := span_of(inst_buf)
	push := Inst_Push{positions = pptr, insts = iptr, uBase = BASE}
	spans := [?]Gpu_Span{pspan, ispan}
	positions := make([][4]f32, N, context.temp_allocator)
	record := m.varying_floats
	vary := make([]f32, N * record, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	offsets: map[string]int
	defer delete(offsets)
	for o in m.stage_outputs {
		offsets[o.name] = o.offset
	}
	for inst in ([?]int{0, 3, 7}) {
		run_vertex(&m.program, slice.to_bytes([]Inst_Push{push}), N, positions, vary, &scratch, {spans = spans[:], first_vertex = FIRST_V, instance = inst})
		d := BASE + inst
		off := [4]f32{f32(100 * d), f32(100 * d + 1), f32(100 * d + 2), f32(100 * d + 3)} if d < INSTS else {}
		col := [4]f32{f32(100 * d + 4), f32(100 * d + 5), f32(100 * d + 6), f32(100 * d + 7)} if d < INSTS else {}
		for i in 0 ..< N {
			near(t, positions[i], [4]f32{f32(i), 0.5, 0, 1} + off)
			r := vary[i * record:]
			testing.expect_value(t, transmute(i32)r[offsets["iid"]], i32(inst))
			testing.expect_value(t, transmute(i32)r[offsets["vid"]], i32(FIRST_V + i))
			vid_bias := f32(FIRST_V + i) * 0.01
			near(t, {r[offsets["vcol"]], r[offsets["vcol"] + 1], r[offsets["vcol"] + 2], r[offsets["vcol"] + 3]}, col + {vid_bias, vid_bias, vid_bias, vid_bias})
		}
	}
	// Fragment shader rejects gl_InstanceID; write to gl_InstanceID is rejected; SkSL/Shadertoy reject it.
	fm, ferrs, fok := compile_glsl("out vec4 c;\nvoid main() { c = vec4(float(gl_InstanceID)); }")
	defer destroy(fm)
	testing.expect(t, !fok && strings.contains(format_errors(ferrs, context.temp_allocator), "gl_InstanceID"))
	wm, _, wok := compile_glsl("void main() { gl_InstanceID = 1; gl_Position = vec4(0.0); }", {stage = .Vertex})
	defer destroy(wm)
	testing.expect(t, !wok)
	sm, _, sok := compile("half4 main(float2 p) { return half4(float(gl_InstanceID)); }")
	defer destroy(sm)
	testing.expect(t, !sok)
}

// sampler2DArray: texture, textureLod and textureSize, the layer rounded
// to nearest even for the host's sampler; textureGrad picks the level
// texture() picks from the same derivatives.
@(test)
test_sampler_array :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
in vec2 st;
uniform sampler2DArray layers;
uniform sampler2D flat2d;
uniform float uLayer;
layout(location = 0) out vec4 implicit;
layout(location = 1) out vec4 explicit;
layout(location = 2) out vec4 size;
layout(location = 3) out vec4 grad;
layout(location = 4) out vec4 grad2d;
vec4 pick(sampler2DArray s, vec3 c) { return textureLod(s, c, 1.0); }
void main() {
    implicit = texture(layers, vec3(st, uLayer));
    explicit = pick(layers, vec3(st, uLayer + 1.0));
    size = vec4(textureSize(layers, 1), 0.0);
    grad = textureGrad(layers, vec3(st, 0.0), dFdx(st), dFdy(st)) - texture(layers, vec3(st, 0.0));
    grad2d = textureGrad(flat2d, st, dFdx(st) * 4.0, dFdy(st)) - texture(flat2d, st, 2.0);
}`
	m, errs, ok := compile_glsl(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	for want in ([]string{"tables.tex2d_array[", "oksl_sample_bias(", "rint(z)", ".get_array_size()", "gradient2d("}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_sampler_array", m.spirv)
	}
	make_array_uv :: proc(w, h, layers, mips: int) -> Channel_Image {
		fill :: proc(lw, lh, layers, level: int) -> []f32 {
			px := make([]f32, lw * lh * layers * 4, context.temp_allocator)
			for ly in 0 ..< layers {
				for y in 0 ..< lh {
					for x in 0 ..< lw {
						i := ((ly * lh + y) * lw + x) * 4
						px[i + 0] = (f32(x) + 0.5) / f32(lw)
						px[i + 1] = f32(level)
						px[i + 2] = f32(ly)
						px[i + 3] = 0
					}
				}
			}
			return px
		}
		img := Channel_Image{format = .F32, data = fill(w, h, layers, 0), width = w, height = h, layers = layers, components = 4}
		lvls := make([]Channel_Level, mips - 1, context.temp_allocator)
		for l in 1 ..< mips {
			lw, lh := max(w >> uint(l), 1), max(h >> uint(l), 1)
			lvls[l - 1] = {texels = slice.to_bytes(fill(lw, lh, layers, l)), width = lw, height = lh}
		}
		img.levels = lvls
		return img
	}
	// st steps 1/16 across and 1/8 down a pixel: 4 x 4 texels of the
	// 64x32 array (lod 2), 8 x 8 of the 128x64 2D one.
	W, H :: 8, 2
	targets: [5][W * H][4]f32
	slices := [5][][4]f32{targets[0][:], targets[1][:], targets[2][:], targets[3][:], targets[4][:]}
	varyings := []Varying{{dx = {1.0 / 16, 0, 0, 0}, dy = {0, 1.0 / 8, 0, 0}}}
	textures := [2]Channel_Image{make_array_uv(64, 32, 6, 4), make_uv_channel(128, 64, 1, mip_count = 6)}
	block := alloc_block(m.block_size)
	// 2.5 rounds to 2 and 3.5 to 4 (nearest even).
	testing.expect(t, set_uniform(m, block, "uLayer", {2.5}))
	run_targets_fixed(m, block, W, H, slices[:], textures[:], {varyings = varyings})
	for i in 0 ..< W * H {
		x1 := (f32(int(((f32(i % W) + 0.5) / 16) * 32)) + 0.5) / 32
		x0 := (f32(i % W) + 0.5) / 16
		near(t, targets[0][i], {x0, 2, 2, 0})
		near(t, targets[1][i], {x1, 1, 4, 0})
		near(t, targets[2][i], {32, 16, 6, 0})
		near(t, targets[3][i], {0, 0, 0, 0})
		near(t, targets[4][i], {0, 0, 0, 0})
	}

	// An infinite layer saturates to layers-1 (5) and NaN is 0.
	for c in ([][2]f32{{math.inf_f32(1), 5}, {math.nan_f32(), 0}}) {
		testing.expect(t, set_uniform(m, block, "uLayer", {c[0]}))
		run_targets_fixed(m, block, W, H, slices[:], textures[:], {varyings = varyings})
		testing.expect_value(t, targets[0][0].z, c[1])
	}

	// The header profiles' channels are 2D.
	sm, serrs, sok := compile_shadertoy("uniform sampler2DArray a;\nvoid mainImage(out vec4 o, in vec2 p) { o = vec4(1); }")
	defer destroy(sm)
	testing.expect(t, !sok && strings.contains(format_errors(serrs, context.temp_allocator), "sampler2DArray is GLSL's"))
	// texelFetch takes a sampler2D.
	fm, _, fok := compile_glsl("uniform sampler2DArray a;\nout vec4 c;\nvoid main() { c = texelFetch(a, ivec2(0), 0); }")
	defer destroy(fm)
	testing.expect(t, !fok)
}

// GLSL binds up to 15 fixed-rule samplers (fitting inside 128-byte Oksl_Push),
// the header profiles four channels; sampling works for running lanes.
@(test)
test_samplers :: proc(t: ^testing.T) {
	FIXED_SAMPLER_MAX :: (PUSH_MAX_BYTES - GPU_PTR_SIZE) / (HANDLE_SIZE * 2)
	b := strings.builder_make(context.temp_allocator)
	for i in 0 ..< FIXED_SAMPLER_MAX {
		fmt.sbprintf(&b, "uniform sampler2D s%d;\n", i)
	}
	strings.write_string(&b, "out vec4 c;\nvoid main() {\n    c = vec4(0.0);\n    if (gl_FragCoord.x > 2.0) { return; }\n")
	for i in 0 ..< FIXED_SAMPLER_MAX {
		fmt.sbprintf(&b, "    c += textureLod(s%d, vec2(0.5), 0.0);\n", i)
	}
	strings.write_string(&b, "}\n")
	m, errs, ok := compile_glsl(strings.to_string(b))
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, m.num_samplers, FIXED_SAMPLER_MAX)
	testing.expect_value(t, m.channel_names[FIXED_SAMPLER_MAX - 1], "s14")
	if have_spirv_val() {
		expect_valid_spirv(t, "test_samplers", m.spirv)
	}
	// 4x2: x > 2 returns early in half the lanes.
	textures := make([]Channel_Image, FIXED_SAMPLER_MAX, context.temp_allocator)
	for i in 0 ..< FIXED_SAMPLER_MAX {
		textures[i] = make_uv_channel(1, 1, i)
		textures[i].data[0] = f32(i)
		textures[i].data[1] = 0
		textures[i].data[2] = 0
		textures[i].data[3] = 0
	}
	block := alloc_block(m.block_size)
	out := make([][4]f32, 8, context.temp_allocator)
	run_f32_fixed(m, block, 4, 2, out, textures)
	near(t, out[0], {105, 0, 0, 0})
	near(t, out[3], {0, 0, 0, 0})

	// A discarded lane still samples for its quad (as a GPU's helper), so
	// derivatives of the result stay the quad's.
	dm, derrs, dok := compile_glsl("uniform sampler2D tex;\nin vec2 uv;\nout vec4 c;\nvoid main() {\n    if (int(gl_FragCoord.x) % 2 == 1) { discard; }\n    vec4 s = textureLod(tex, uv, 0.0);\n    c = vec4(dFdx(s.x), dFdy(s.y), 0.0, 1.0);\n}")
	defer destroy(dm)
	if testing.expectf(t, dok, "%s", format_errors(derrs, context.temp_allocator)) {
		dblock := alloc_block(max(dm.block_size, 16))
		dout := make([][4]f32, 8, context.temp_allocator)
		dtex := [1]Channel_Image{make_uv_channel(4, 2, 0)}
		run_f32_fixed(dm, dblock, 4, 2, dout, dtex[:])
		for x in ([]int{0, 2}) {
			near(t, dout[x], {0.25, 0.5, 0, 1})
		}
	}

	b16 := strings.builder_make(context.temp_allocator)
	for i in 0 ..< SAMPLER_COUNT {
		fmt.sbprintf(&b16, "uniform sampler2D s%d;\n", i)
	}
	strings.write_string(&b16, "out vec4 c;\nvoid main() {\n    c = vec4(0.0);\n")
	for i in 0 ..< SAMPLER_COUNT {
		fmt.sbprintf(&b16, "    c += textureLod(s%d, vec2(0.5), 0.0);\n", i)
	}
	strings.write_string(&b16, "}\n")
	m16, e16, ok16 := compile_glsl(strings.to_string(b16))
	defer destroy(m16)
	testing.expect(t, !ok16 && len(e16) > 0 && e16[0].code == .Push_Too_Large)

	strings.write_string(&b16, "uniform sampler2D s16;\n")
	em, eerrs, eok := compile_glsl(strings.to_string(b16))
	defer destroy(em)
	testing.expect(t, !eok && strings.contains(format_errors(eerrs, context.temp_allocator), "at most 16 sampler2D uniforms"))
	five := "uniform shader a;\nuniform shader b;\nuniform shader c;\nuniform shader d;\nuniform shader e;\nhalf4 main(float2 p) { return a.eval(p); }"
	testing.expect(t, strings.contains(errors_of(five), "at most 4 shader uniforms"))
}

// Instructions of a SPIR-V module whose opcode is `op`.
@(private = "file")
spirv_count :: proc(words: []u32, op: u32) -> int {
	n := 0
	for i := 5; i < len(words); i += int(words[i] >> 16) {
		if words[i] & 0xffff == op {
			n += 1
		}
		if words[i] >> 16 == 0 {
			break
		}
	}
	return n
}

// What o3d's software rasterizer hands run_fragment beyond colours and
// floats: gl_SampleMask[0] out per lane, gl_FragCoord.z in, and fine
// derivatives in SPIR-V, as the interpreter computes them.
@(test)
test_fragment_extras :: proc(t: ^testing.T) {
	src := `#version 300 es
precision highp float;
layout(location = 0) out vec4 c;
layout(location = 2) out ivec2 cell;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    gl_SampleMask[0] = (p.x + 3 * p.y) & 15;
    c = vec4(gl_FragCoord.z, dFdx(gl_FragCoord.z), fwidth(gl_FragCoord.x), 1.0);
    cell = p - 1;
}`
	m, errs, ok := compile_glsl(src)
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	for want in ([]string{"uint out_gl_SampleMask [[sample_mask]];", "oksl_out.out_gl_SampleMask = uint(g.out_gl_SampleMask[0]);"}) {
		testing.expectf(t, strings.contains(m.msl, want), "MSL lacks %s", want)
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "test_fragment_extras", m.spirv)
	}
	// OpDPdxFine and OpFwidthFine, not OpDPdx / OpFwidth.
	testing.expect_value(t, spirv_count(m.spirv, 210), 1)
	testing.expect_value(t, spirv_count(m.spirv, 212), 1)
	testing.expect_value(t, spirv_count(m.spirv, 207) + spirv_count(m.spirv, 209), 0)

	Q :: LANES / 4 + 1
	origin := make([][2]i32, Q, context.temp_allocator)
	depth := make([]f32, Q * 4, context.temp_allocator)
	for q in 0 ..< Q {
		origin[q] = {i32(q * 2), 6}
		for i in 0 ..< 4 {
			depth[q * 4 + i] = 0.25 + 0.01 * f32(q * 2 + (i & 1))
		}
	}
	// Every location: 0, nothing at 1, 2 (an ivec2, as floats).
	out := make([][4]f32, Q * 4, context.temp_allocator)
	none := make([][4]f32, Q * 4, context.temp_allocator)
	cells := make([][4]f32, Q * 4, context.temp_allocator)
	targets := [3][][4]f32{out, none, cells}
	shaded := make([]Quad_Lanes, Q, context.temp_allocator)
	masks := make([]u32, Q * 4, context.temp_allocator)
	scratch: Scratch
	defer scratch_destroy(&scratch)
	block := alloc_block(max(m.block_size, 16))
	run_fragment(&m.program, block, {count = Q, origin = origin, depth = depth}, targets[:], shaded, &scratch, {}, masks)
	for q in 0 ..< Q {
		for i in 0 ..< 4 {
			x, y := q * 2 + (i & 1), 6 + (i >> 1)
			testing.expect_value(t, masks[q * 4 + i], u32((x + 3 * y) & 15))
			near(t, out[q * 4 + i], {depth[q * 4 + i], 0.01, 1, 1})
			near(t, none[q * 4 + i], {0, 0, 0, 1})
			near(t, cells[q * 4 + i], {f32(x - 1), f32(y - 1), 0, 1})
		}
	}
	// Not written: every sample.
	plain, _, pok := compile_glsl("out vec4 c;\nvoid main() { c = vec4(1.0); }")
	defer destroy(plain)
	testing.expect(t, pok)
	run_fragment(&plain.program, block, {count = Q, origin = origin}, targets[:1], shaded, &scratch, {}, masks)
	testing.expect_value(t, masks[5], ~u32(0))
	// Fragment shaders only.
	vm, verrs, vok := compile_glsl("void main() { gl_SampleMask[0] = 1; gl_Position = vec4(0.0); }", {stage = .Vertex})
	defer destroy(vm)
	testing.expect(t, !vok && strings.contains(format_errors(verrs, context.temp_allocator), "gl_SampleMask"))
}

@(test)
test_if_and_ternary_cond_mutation :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	src := `
uniform float u0;
out vec4 fragColor;

void main() {
    bool b = gl_FragCoord.x < 8.0;
    float r = 0.0;
    if (b) {
        b = false;
        r += 1.0;
    } else {
        r += 10.0;
    }
    bool c = gl_FragCoord.y < 4.0;
    float q = c ? ((c = false) ? 100.0 : 2.0) : 20.0;
    fragColor = vec4(r, q, b ? 1.0 : 0.0, c ? 1.0 : 0.0) + u0 * 0.0;
}
`
	m, errs, ok := compile_glsl(src, {no_spirv = true, no_msl = true})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	out := make([][4]f32, 16 * 8, context.temp_allocator)
	run_f32_fixed(m, block, 16, 8, out)
	for y in 0 ..< 8 {
		for x in 0 ..< 16 {
			got := out[y * 16 + x]
			want_r := f32(1) if x < 8 else f32(10)
			want_q := f32(2) if y < 4 else f32(20)
			near(t, got, {want_r, want_q, 0, 0})
		}
	}
}

@(test)
test_nan_and_jit_parity :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	src := `
push NanPush {
    readonly uint* words;
    float uZero;
    float uVal;
    uint uBig0;
    uint uBig1;
} p;
out vec4 fragColor;

void main() {
    float nan_v = p.uZero / p.uZero;
    float pos_inf = 1.0 / p.uZero;
    float neg_inf = -1.0 / p.uZero;

    float c_nan = clamp(nan_v, 0.25, 0.75);
    float ss_nan = smoothstep(0.0, 1.0, nan_v);
    float mn_nan_first = min(nan_v, p.uVal);
    float mn_nan_second = min(p.uVal, nan_v);
    float mx_nan_first = max(nan_v, p.uVal);
    float mx_nan_second = max(p.uVal, nan_v);

    int i_nan = int(nan_v);
    int i_hi = int(pos_inf);
    int i_lo = int(neg_inf);
    uint u_nan = uint(nan_v);
    uint u_neg = uint(-3.0 + p.uZero);
    uint u_hi = uint(pos_inf);
    float uf0 = float(p.uBig0);
    float uf1 = float(p.uBig1);

    uint lane = uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 4u;
    uint bw = p.words[lane];
    float arr[4] = float[4](1.0, 2.0, 3.0, 4.0);
    float dyn_v = arr[int(lane & 3u)];

    float flags = float(
        (isnan(mn_nan_first) ? 1 : 0) +
        (isnan(mx_nan_first) ? 2 : 0) +
        (i_nan == 0 ? 4 : 0) +
        (i_hi == 2147483647 ? 8 : 0) +
        (i_lo == (-2147483647 - 1) ? 16 : 0) +
        (u_nan == 0u ? 32 : 0) +
        (u_neg == 0u ? 64 : 0) +
        (u_hi == 4294967295u ? 128 : 0)
    );
    fragColor = vec4(
        c_nan + ss_nan,
        mn_nan_second + mx_nan_second,
        flags + float(bw) + dyn_v,
        uf0 - uf1
    );
}
`
	m, errs, ok := compile_glsl(src, {no_spirv = true, no_msl = true})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	words := [6]u32{10, 20, 30, 40, 50, 60}
	Nan_Push :: struct {
		words: u64,
		uZero: f32,
		uVal:  f32,
		uBig0: u32,
		uBig1: u32,
	}
	wptr, wspan := span_of(words[:])
	push := Nan_Push{words = wptr, uZero = 0, uVal = 1.5, uBig0 = 0xffff_ffff, uBig1 = 0x8000_0001}
	opts := Run_Options{spans = {wspan}}

	out_jit := make([][4]f32, 6 * 3, context.temp_allocator)
	out_vm := make([][4]f32, 6 * 3, context.temp_allocator)
	run_f32(&m.program, slice.to_bytes([]Nan_Push{push}), 6, 3, out_jit, temp_scratch(), opts)

	p_vm := m.program
	p_vm.jit_body = nil
	p_vm.jit_init = nil
	run_f32(&p_vm, slice.to_bytes([]Nan_Push{push}), 6, 3, out_vm, temp_scratch(), opts)

	// The arm64 JIT's min and max are fminnm and fmaxnm (README): a NaN
	// operand gives the other, so flags 1 and 2 stay clear there.
	native := f32(3) if JIT_A64 && m.program.jit_body != nil else 0
	for i in 0 ..< len(out_jit) {
		x, y := i % 6, i / 6
		lane := u32(x + y * 4)
		want_bw := f32(words[lane]) if int(lane) < len(words) else 0
		want_dyn := f32((lane & 3) + 1)
		near(t, out_jit[i], {0.25, 3.0, 255.0 - native + want_bw + want_dyn, f32(u32(0xffff_ffff)) - f32(u32(0x8000_0001))})
		want := out_vm[i]
		want.z -= native
		testing.expect_value(t, transmute([4]u32)out_jit[i], transmute([4]u32)want)
	}

	// Clamp with NaN bounds and bound Channel_Image parity (JIT vs interpreter).
	{
		tex_src := `
uniform float uz;
uniform sampler2D tex;
out vec4 fragColor;
void main() {
	float n = uz / uz;
	float x = gl_FragCoord.x - 2.0;
	vec4 s = texture(tex, gl_FragCoord.xy * 0.25);
	fragColor = vec4(clamp(x, n, 1.0), clamp(x, -1.0, n), clamp(n, n, 2.0), s.x);
}
`
		mt, terrs, tok := compile_glsl(tex_src, {no_spirv = true, no_msl = true})
		defer destroy(mt)
		if !testing.expectf(t, tok, "%s", format_errors(terrs, context.temp_allocator)) {
			return
		}
		tblock := alloc_block(max(mt.block_size, 16))
		set_uniform(mt, tblock, "uz", {0.0})
		px_val := [4]f32{0xfe, 0, 0, 1}
		tex := Channel_Image{format = .F32, data = px_val[:], width = 1, height = 1, components = 4}

		tout_jit := make([][4]f32, 4 * 2, context.temp_allocator)
		tout_vm := make([][4]f32, 4 * 2, context.temp_allocator)
		run_f32_fixed(mt, tblock, 4, 2, tout_jit, {tex})
		pm := mt.program
		pm.jit_body = nil
		pm.jit_init = nil
		fp: Fixed_Push
		tpush, tro := fixed_push(&fp, mt, tblock, {tex})
		run_f32(&pm, tpush, 4, 2, tout_vm, temp_scratch(), tro)

		for i in 0 ..< len(tout_jit) {
			testing.expect_value(t, transmute([4]u32)tout_jit[i], transmute([4]u32)tout_vm[i])
			testing.expect_value(t, tout_jit[i][3], f32(0xfe))
		}
	}
}

// ---- compute shaders ----------------------------------------------------------------

@(private = "file")
compile_compute :: proc(src: string) -> (^Module, []Error, bool) {
	return compile_glsl(src, {profile = .Glsl, stage = .Compute})
}

// Bit-exact RGBA8 -> NV12 Q16/Q18 reference matching oicut/video/color.odin.
@(test)
test_compute_nv12 :: proc(t: ^testing.T) {
	src_bytes, rerr := os.read_entire_file("testdata/nv12.comp", context.temp_allocator)
	if !testing.expectf(t, rerr == nil, "read nv12.comp: %v", rerr) {
		return
	}
	m, errs, ok := compile_compute(string(src_bytes))
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expect_value(t, m.threadcount, [3]u32{8, 8, 1})
	testing.expect_value(t, m.num_samplers, 0)
	testing.expect_value(t, m.push.name, "Nv12Push")
	// Barrier-free compute runs in the JIT where there is one.
	when JIT_ENABLED {
		testing.expect_value(t, m.program.jit_body != nil, jit_ready)
	} else {
		testing.expect(t, m.program.jit_body == nil)
	}

	// Non-multiple-of-8 frame (34x18) with padded row stride on both the
	// source RGBA8 image (148 bytes/row) and NV12 output (40 bytes/row).
	W, H :: 34, 18
	SRC_STRIDE :: W * 4 + 12
	Y_STRIDE :: 40
	CHROMA_OFFSET :: Y_STRIDE * H
	OUT_WORDS :: (CHROMA_OFFSET + Y_STRIDE * (H / 2)) / 4

	rgba := make([]u8, SRC_STRIDE * H, context.temp_allocator)
	for &b in rgba {
		b = 0xdd
	}
	corners := [][3]u8 {
		{0, 0, 0},
		{255, 255, 255},
		{255, 0, 0},
		{0, 255, 0},
		{0, 0, 255},
		{255, 255, 0},
		{0, 255, 255},
		{255, 0, 255},
	}
	for y in 0 ..< H {
		row := rgba[y * SRC_STRIDE:]
		for x in 0 ..< W {
			idx := y * W + x
			c: [3]u8
			if idx < len(corners) {
				c = corners[idx]
			} else {
				c = {u8((x * 37 + y * 13 + 7) & 0xff), u8((x * 19 + y * 53 + 101) & 0xff), u8((x * 71 + y * 29 + 211) & 0xff)}
			}
			row[x * 4 + 0] = c[0]
			row[x * 4 + 1] = c[1]
			row[x * 4 + 2] = c[2]
			row[x * 4 + 3] = u8((x + y) & 0xff)
		}
	}

	q16 :: proc(v: f64) -> i32 {
		return i32(math.round(v * 65536.0))
	}

	Config :: struct {
		kr, kb:     f64,
		full_range: bool,
	}
	configs := []Config {
		{0.2126, 0.0722, false}, // BT.709 limited
		{0.2126, 0.0722, true},  // BT.709 full
		{0.2990, 0.1140, false}, // BT.601 limited
		{0.2990, 0.1140, true},  // BT.601 full
	}

	Nv12_Push :: struct {
		source:      u32,
		_pad:        u32,
		destination: u64,
		ky:          [4]i32,
		ku:          [4]i32,
		kv:          [4]i32,
		size:        [4]u32,
	}
	#assert(size_of(Nv12_Push) == 80)
	got_words := make([]u32, OUT_WORDS, context.temp_allocator)
	want_bytes := make([]u8, OUT_WORDS * 4, context.temp_allocator)
	gptr, gspan := span_of(got_words)

	for cfg in configs {
		ys := (255.0 if cfg.full_range else 219.0) / 255.0
		cs := (255.0 if cfg.full_range else 224.0) / 255.0
		yr := q16(cfg.kr * ys)
		yb := q16(cfg.kb * ys)
		yg := q16(ys) - yr - yb
		y_bias := ((i32(0) if cfg.full_range else i32(16 << 16)) + (1 << 15))

		cb := cs / (2.0 * (1.0 - cfg.kb))
		cr := cs / (2.0 * (1.0 - cfg.kr))
		u0 := q16(-cfg.kr * cb)
		u2 := q16((1.0 - cfg.kb) * cb)
		u1 := -u0 - u2
		v0 := q16((1.0 - cfg.kr) * cr)
		v2 := q16(-cfg.kb * cr)
		v1 := -v0 - v2
		c_bias := i32((128 << 18) + (1 << 17))
		c_max := i32(255)

		ky := [4]i32{yr, yg, yb, y_bias}
		ku := [4]i32{u0, u1, u2, c_bias}
		kv := [4]i32{v0, v1, v2, c_max}
		sz := [4]u32{W, H, Y_STRIDE, CHROMA_OFFSET}

		for &w in got_words {
			w = 0xa5a5_5a5a
		}
		want_words := slice.reinterpret([]u32, want_bytes)
		for &w in want_words {
			w = 0xa5a5_5a5a
		}

		// Reference: nv12.comp processes 8x2 pixel blocks across y_stride.
		fetch_rgb :: proc(rgba: []u8, x, y: int) -> [3]i32 {
			cx := min(x, W - 1)
			cy := min(y, H - 1)
			off := cy * SRC_STRIDE + cx * 4
			return {i32(rgba[off + 0]), i32(rgba[off + 1]), i32(rgba[off + 2])}
		}
		luma :: proc(c: [3]i32, ky: [4]i32) -> u8 {
			return u8(clamp((ky[0] * c[0] + ky[1] * c[1] + ky[2] * c[2] + ky[3]) >> 16, 0, 255))
		}
		for by := 0; by < H; by += 2 {
			for bx := 0; bx < Y_STRIDE; bx += 2 {
				a := fetch_rgb(rgba, bx, by)
				b := fetch_rgb(rgba, bx + 1, by)
				c := fetch_rgb(rgba, bx, by + 1)
				d := fetch_rgb(rgba, bx + 1, by + 1)
				want_bytes[by * Y_STRIDE + bx + 0] = luma(a, ky)
				want_bytes[by * Y_STRIDE + bx + 1] = luma(b, ky)
				want_bytes[(by + 1) * Y_STRIDE + bx + 0] = luma(c, ky)
				want_bytes[(by + 1) * Y_STRIDE + bx + 1] = luma(d, ky)
				s := a + b + c + d
				uv_off := CHROMA_OFFSET + (by / 2) * Y_STRIDE + bx
				want_bytes[uv_off + 0] = u8(clamp((ku[0] * s[0] + ku[1] * s[1] + ku[2] * s[2] + ku[3]) >> 18, 0, kv[3]))
				want_bytes[uv_off + 1] = u8(clamp((kv[0] * s[0] + kv[1] * s[1] + kv[2] * s[2] + ku[3]) >> 18, 0, kv[3]))
			}
		}

		groups := [3]int{((Y_STRIDE / 8) + 7) / 8, ((H / 2) + 7) / 8, 1}
		push := Nv12_Push{source = 0, destination = gptr, ky = ky, ku = ku, kv = kv, size = sz}
		tex := Channel_Image{format = .Rgba8, pixels = rgba, width = W, height = H, stride = SRC_STRIDE}
		run_compute(&m.program, slice.to_bytes([]Nv12_Push{push}), groups, temp_scratch(), {textures = {tex}, spans = {gspan}})

		mismatches := 0
		for i in 0 ..< OUT_WORDS {
			if got_words[i] != want_words[i] {
				mismatches += 1
			}
		}
		testing.expectf(t, mismatches == 0, "nv12 mismatch count %d (kr=%v full=%v)", mismatches, cfg.kr, cfg.full_range)
	}
}

// Disjoint workgroup ranges produce the exact same state whether run in one
// call, uneven slices, or across 8 concurrent threads with independent Scratch.
@(test)
test_compute_workgroup_ranges_and_threads :: proc(t: ^testing.T) {
	src_bytes, rerr := os.read_entire_file("testdata/particles.comp", context.temp_allocator)
	if !testing.expectf(t, rerr == nil, "read particles.comp: %v", rerr) {
		return
	}
	m, errs, ok := compile_compute(string(src_bytes))
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}

	GROUPS :: [3]int{5, 3, 2} // 30 workgroups * 32 lanes = 960 invocations
	N_PARTICLES :: 917
	STATE_WORDS :: N_PARTICLES * 8

	forces := make([]u32, 16 * 4, context.temp_allocator)
	for i in 0 ..< len(forces) {
		forces[i] = transmute(u32)(f32((i % 11) - 5) * 0.375)
	}

	init_state :: proc(buf: []u32) {
		for p in 0 ..< N_PARTICLES {
			base := p * 8
			buf[base + 0] = transmute(u32)(f32(p) * 0.25)
			buf[base + 1] = transmute(u32)(f32(p % 17) * -0.5)
			buf[base + 2] = transmute(u32)(f32(p % 9) * 1.125)
			buf[base + 3] = transmute(u32)(0.5 + f32(p % 5) * 0.5)
			buf[base + 4] = transmute(u32)(f32((p % 7) - 3) * 0.125)
			buf[base + 5] = transmute(u32)(f32((p % 5) - 2) * 0.25)
			buf[base + 6] = transmute(u32)(f32((p % 3) - 1) * 0.5)
			buf[base + 7] = u32(p * 3)
		}
	}

	state_single := make([]u32, STATE_WORDS, context.temp_allocator)
	state_sliced := make([]u32, STATE_WORDS, context.temp_allocator)
	state_mt := make([]u32, STATE_WORDS, context.temp_allocator)
	init_state(state_single)
	init_state(state_sliced)
	init_state(state_mt)

	Particle_Push :: struct {
		items:    u64,
		impulses: u64,
		uDt:      f32,
		uCount:   u32,
	}
	fptr, fspan := span_of(forces)
	s1ptr, s1span := span_of(state_single)
	s2ptr, s2span := span_of(state_sliced)
	s3ptr, s3span := span_of(state_mt)

	// 1. Full dispatch in one call.
	push_single := Particle_Push{items = s1ptr, impulses = fptr, uDt = 0.0625, uCount = N_PARTICLES}
	run_compute(&m.program, slice.to_bytes([]Particle_Push{push_single}), GROUPS, temp_scratch(), {spans = {fspan, s1span}})

	// 2. Uneven range splits + zero/clamped/out-of-range slices.
	push_sliced := Particle_Push{items = s2ptr, impulses = fptr, uDt = 0.0625, uCount = N_PARTICLES}
	opts_sliced := Run_Options{spans = {fspan, s2span}}
	ps := slice.to_bytes([]Particle_Push{push_sliced})
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 0, 0)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, -4, 0)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 0, 1)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 1, 7)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 8, 13)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 21, 99)
	run_compute(&m.program, ps, GROUPS, temp_scratch(), opts_sliced, 30, 5)

	// 3. 8 OS threads concurrently running disjoint workgroup slices.
	Worker :: struct {
		prog:  ^Program,
		push:  Particle_Push,
		spans: [2]Gpu_Span,
		first: int,
		count: int,
	}
	WORKERS :: 8
	workers: [WORKERS]Worker
	threads: [WORKERS]^thread.Thread
	push_mt := Particle_Push{items = s3ptr, impulses = fptr, uDt = 0.0625, uCount = N_PARTICLES}
	for w in 0 ..< WORKERS {
		workers[w] = {
			prog  = &m.program,
			push  = push_mt,
			spans = {fspan, s3span},
			first = w * 4,
			count = 4,
		}
		threads[w] = thread.create_and_start_with_poly_data(&workers[w], proc(wk: ^Worker) {
			sc: Scratch
			defer scratch_destroy(&sc)
			run_compute(wk.prog, slice.to_bytes([]Particle_Push{wk.push}), GROUPS, &sc, {spans = wk.spans[:]}, wk.first, wk.count)
		})
	}
	for th in threads {
		thread.join(th)
		thread.destroy(th)
	}

	for i in 0 ..< STATE_WORDS {
		if state_sliced[i] != state_single[i] || state_mt[i] != state_single[i] {
			testing.expectf(t, false, "word %d mismatch: single=%08x sliced=%08x mt=%08x", i, state_single[i], state_sliced[i], state_mt[i])
			break
		}
	}
}

// Oplat storage image formats (rgba8, rgba16f), IEEE-754 RNE f16 conversion,
// row stride padding, imageSize, and OOB / 0x0 load/store safety.
@(test)
test_compute_image_formats_and_bounds :: proc(t: ^testing.T) {
	// 1. rgba16f RNE rounding, subnormals, overflow, -0.0, NaN, and roundtrip load.
	src_f16 := `#version 310 es
layout(local_size_x = 16) in;
push F16Push {
    layout(rgba16f) highp image2D im16;
    vec4* vals;
    int uMode;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= 10u) return;
    if (p.uMode == 0) {
        imageStore(p.im16, ivec2(int(i), 0), p.vals[i]);
    } else {
        p.vals[i] = imageLoad(p.im16, ivec2(int(i), 0));
    }
}`
	mf16, ef16, ok16 := compile_compute(src_f16)
	defer destroy(mf16)
	if !testing.expectf(t, ok16, "%s", format_errors(ef16, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "f16", mf16.spirv)
	}
	tie_even := math.ldexp_f32(1.0, 0) + math.ldexp_f32(1.0, -11)       // 1.0 + 0.5 ulp -> rounds to even (0x3c00)
	tie_odd := math.ldexp_f32(1.0, 0) + math.ldexp_f32(3.0, -11)        // 1.0 + 1.5 ulp -> rounds to even (0x3c02)
	min_sub := math.ldexp_f32(1.0, -24)                                 // 0x0001
	sub_tie_zero := math.ldexp_f32(1.0, -25)                            // 0.5 * min_sub -> 0x0000 (even)
	sub_tie_up := math.ldexp_f32(3.0, -25)                              // 1.5 * min_sub -> 0x0002 (even)
	neg_zero := transmute(f32)u32(0x8000_0000)
	qnan := transmute(f32)u32(0x7fc0_1234)

	vals := make([][4]f32, 10, context.temp_allocator)
	vals[0] = {1.0, -2.5, 0.0, neg_zero}
	vals[1] = {tie_even, tie_odd, min_sub, sub_tie_zero}
	vals[2] = {sub_tie_up, 65504.0, 65519.996, 65520.0} // 65519.996 < 65504 + 16 -> 65504 (even); 65520.0 == tie -> +Inf (even 0x7c00)
	vals[3] = {math.inf_f32(1), math.inf_f32(-1), qnan, -65504.0}
	for i in 4 ..< 10 {
		vals[i] = {f32(i), -f32(i), f32(i) * 0.5, 1.0}
	}

	f16_words := make([][4]u16, 10, context.temp_allocator)
	f16_img := Storage_Image{data = slice.to_bytes(f16_words), width = 10, height = 1, format = .Rgba16f}
	F16_Push :: struct {
		im16:  u32,
		_pad:  u32,
		vals:  u64,
		uMode: i32,
	}
	vptr, vspan := span_of(vals)
	p16 := F16_Push{im16 = 0, vals = vptr, uMode = 0}
	run_compute(&mf16.program, slice.to_bytes([]F16_Push{p16}), {1, 1, 1}, temp_scratch(), {images = {f16_img}, spans = {vspan}})

	testing.expect_value(t, f16_words[0], [4]u16{0x3c00, 0xc100, 0x0000, 0x8000})
	testing.expect_value(t, f16_words[1], [4]u16{0x3c00, 0x3c02, 0x0001, 0x0000})
	testing.expect_value(t, f16_words[2], [4]u16{0x0002, 0x7bff, 0x7bff, 0x7c00})
	testing.expect_value(t, f16_words[3][0], u16(0x7c00))
	testing.expect_value(t, f16_words[3][1], u16(0xfc00))
	testing.expect(t, (f16_words[3][2] & 0x7c00) == 0x7c00 && (f16_words[3][2] & 0x03ff) != 0)
	testing.expect_value(t, f16_words[3][3], u16(0xfbff))

	// Load back and check IEEE values (+ -0.0 sign bit, Inf, NaN, subnormal).
	for &v in vals {
		v = {-99, -99, -99, -99}
	}
	p16.uMode = 1
	run_compute(&mf16.program, slice.to_bytes([]F16_Push{p16}), {1, 1, 1}, temp_scratch(), {images = {f16_img}, spans = {vspan}})
	testing.expect_value(t, vals[0][0], f32(1.0))
	testing.expect_value(t, vals[0][1], f32(-2.5))
	testing.expect_value(t, transmute(u32)vals[0][3], u32(0x8000_0000))
	testing.expect_value(t, vals[1][2], min_sub)
	testing.expect_value(t, vals[2][1], f32(65504.0))
	testing.expect(t, math.is_inf(vals[2][3], 1))
	testing.expect(t, math.is_inf(vals[3][0], 1) && math.is_inf(vals[3][1], -1) && math.is_nan(vals[3][2]))

	// 2. rgba8 stride/clamp/NaN, rgba16f imageSize, and OOB load/store safety.
	src_all := `#version 310 es
layout(local_size_x = 8) in;
push ImgAllPush {
    layout(rgba8) writeonly highp image2D out8;
    layout(rgba16f) highp image2D rwf;
    uvec4* info;
} p;
void main() {
    int i = int(gl_LocalInvocationIndex);
    vec4 lf = imageLoad(p.rwf, ivec2(i, 0));     // in-bounds for i < 4, OOB for i >= 4
    ivec2 sz = imageSize(p.out8);
    p.info[i] = uvec4(
        floatBitsToUint(lf.w) ^ (uint(lf.y == 0.0 && lf.z == 0.0) << 31u),
        floatBitsToUint(lf.x),
        0u,
        uint(sz.x * 100 + sz.y)
    );
    imageStore(p.rwf, ivec2(i, 0), vec4(lf.x + 2.5, 0.0, 0.0, 1.0));
    float nanv = uintBitsToFloat(0x7fc00000u);
    imageStore(p.out8, ivec2(i - 1, i & 1), vec4(-0.5, 1.5, 100.0 / 255.0, nanv));
    // OOB pointer store is masked off cleanly.
    if (i == 7) {
        p.info[99] = uvec4(1u);
    }
}`
	mall, eall, okall := compile_compute(src_all)
	defer destroy(mall)
	if !testing.expectf(t, okall, "%s", format_errors(eall, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "all_formats", mall.spirv)
	}

	// out8 is 3x2 with stride = 20 bytes (8 padding bytes per row filled with 0xaa).
	out8_bytes := make([]u8, 20 * 2, context.temp_allocator)
	for &b in out8_bytes {
		b = 0xaa
	}
	// rwf is 4x1 rgba16f initialized to {1.25, -3.0, 0.0, 10.5} in x, {0,0,1} in yzw.
	rwf_px := [4][4]f32{{1.25, 0, 0, 1}, {-3.0, 0, 0, 1}, {0.0, 0, 0, 1}, {10.5, 0, 0, 1}}
	rwf_f16 := make([][4]u16, 4, context.temp_allocator)
	for px, i in rwf_px {
		for c in 0 ..< 4 {
			rwf_f16[i][c] = f32_to_f16(px[c])
		}
	}
	probe_words := make([][4]u32, 8, context.temp_allocator)

	All_Push :: struct {
		out8: u32,
		rwf:  u32,
		info: u64,
	}
	pptr, pspan := span_of(probe_words)
	pall := All_Push{out8 = 0, rwf = 1, info = pptr}
	imgs := []Storage_Image {
		{data = out8_bytes, width = 3, height = 2, stride = 20, format = .Rgba8},
		{data = slice.to_bytes(rwf_f16), width = 4, height = 1, format = .Rgba16f},
	}
	run_compute(&mall.program, slice.to_bytes([]All_Push{pall}), {1, 1, 1}, temp_scratch(), {images = imgs, spans = {pspan}})

	for i in 0 ..< 8 {
		want_w_bits := (transmute(u32)f32(1.0) if i < 4 else u32(0)) | (1 << 31)
		testing.expect_value(t, probe_words[i][0], want_w_bits)
		testing.expect_value(t, probe_words[i][1], transmute(u32)rwf_px[i][0] if i < 4 else u32(0))
		testing.expect_value(t, probe_words[i][3], u32(302))
	}
	want_stored := [4]f32{3.75, -0.5, 2.5, 13.0}
	for i in 0 ..< 4 {
		testing.expect_value(t, rwf_f16[i][0], f32_to_f16(want_stored[i]))
	}
	// Check rgba8 written texels (i=1 -> (0,1), i=2 -> (1,0), i=3 -> (2,1); i=0 -> (-1,0) OOB; i>=4 -> x>=3 OOB)
	// and verify row padding bytes [12..20) remain untouched (0xaa).
	testing.expect_value(t, [4]u8{out8_bytes[4], out8_bytes[5], out8_bytes[6], out8_bytes[7]}, [4]u8{0, 255, 100, 0})
	testing.expect_value(t, [4]u8{out8_bytes[20], out8_bytes[21], out8_bytes[22], out8_bytes[23]}, [4]u8{0, 255, 100, 0})
	testing.expect_value(t, [4]u8{out8_bytes[28], out8_bytes[29], out8_bytes[30], out8_bytes[31]}, [4]u8{0, 255, 100, 0})
	for row in 0 ..< 2 {
		for b in 12 ..< 20 {
			testing.expect_value(t, out8_bytes[row * 20 + b], u8(0xaa))
		}
	}

	// Valid 0x0 empty Storage_Images drop stores and return (0, 0, 0, 0) on loads.
	empty_res := make([][4]u32, 8, context.temp_allocator)
	eptr, espan := span_of(empty_res)
	empty_push := All_Push{out8 = 0, rwf = 1, info = eptr}
	empty_imgs := []Storage_Image {
		{width = 0, height = 0, format = .Rgba8},
		{width = 0, height = 0, format = .Rgba16f},
	}
	run_compute(&mall.program, slice.to_bytes([]All_Push{empty_push}), {1, 1, 1}, temp_scratch(), {images = empty_imgs, spans = {espan}})
	for i in 0 ..< 8 {
		testing.expect_value(t, empty_res[i][0], u32(0x8000_0000))
		testing.expect_value(t, empty_res[i][1], u32(0))
		testing.expect_value(t, empty_res[i][3], u32(0))
	}
}

// Buffer lvalues (non-contiguous/composed swizzles, dynamic vector component,
// pre/post ++/--, out/inout args, writeonly stores), >64-lane multi-chunk
// workgroups, gl_WorkGroupSize constant expressions, and RW-to-RO/WO image params.
@(test)
test_compute_buffer_lvalues_and_workgroup_size :: proc(t: ^testing.T) {
	src_lval := `#version 310 es
layout(local_size_x = 4) in;
struct Item {
    vec4 v;
    ivec4 iv;
};
push LvalPush {
    Item* items;
    writeonly uvec4* res;
} p;

void set_out(out vec2 q) { q = vec2(9.0, 10.0); }
void bump_inout(inout float x) { x += 3.5; }

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= 4u) return;
    // Non-contiguous and composed swizzle stores + compound assignment.
    p.items[i].v.zx = vec2(10.0, 20.0);
    p.items[i].v.zyx.xz += vec2(1.0, 2.0); // .z += 1 -> 11, .x += 2 -> 22
    // Dynamic component store and compound assignment.
    int c = int(i & 3u);
    p.items[i].v[c] += 100.0;
    // Pre and post increment/decrement on buffer elements.
    int pre = ++p.items[i].iv.x;
    int post = p.items[i].iv.y--;
    // out and inout parameters backed by buffer lvalues.
    set_out(p.items[i].v.yw);
    bump_inout(p.items[i].v.w); // 10.0 + 3.5 = 13.5
    p.res[i] = uvec4(uint(pre), uint(post), uint(p.items[i].iv.y), i);
}`
	ml, el, okl := compile_compute(src_lval)
	defer destroy(ml)
	if !testing.expectf(t, okl, "%s", format_errors(el, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "buffer_lvalues", ml.spirv)
	}

	Item_CPU :: struct {
		v:  [4]f32,
		iv: [4]i32,
	}
	items := make([]Item_CPU, 4, context.temp_allocator)
	for i in 0 ..< 4 {
		items[i] = {v = {1, 2, 3, 4}, iv = {10 + i32(i), 20 + i32(i), 0, 0}}
	}
	res_out := make([][4]u32, 4, context.temp_allocator)
	Lval_Push :: struct {
		items: u64,
		res:   u64,
	}
	iptr, ispan := span_of(items)
	rptr, rspan := span_of(res_out)
	lp := Lval_Push{items = iptr, res = rptr}
	run_compute(&ml.program, slice.to_bytes([]Lval_Push{lp}), {1, 1, 1}, temp_scratch(), {spans = {ispan, rspan}})

	for i in 0 ..< 4 {
		want_v := [4]f32{22, 9, 11, 13.5}
		if i == 0 {
			want_v[0] += 100
		} else if i == 2 {
			want_v[2] += 100
		}
		near(t, items[i].v, want_v)
		testing.expect_value(t, items[i].iv[0], 11 + i32(i))
		testing.expect_value(t, items[i].iv[1], 19 + i32(i))
		testing.expect_value(t, res_out[i], [4]u32{u32(11 + i), u32(20 + i), u32(19 + i), u32(i)})
	}

	// 256-lane workgroup (4 chunks of 64 lanes), gl_WorkGroupSize constant array,
	// and passing a RW image2D to both readonly and writeonly helper params.
	src_256 := `#version 310 es
layout(local_size_x = 256) in;
const uint CHUNKS = gl_WorkGroupSize.x / 64u;
push HistPush {
    layout(rgba16f) highp image2D hist;
} p;

vec4 read_slot(readonly highp image2D im, int x) {
    return imageLoad(im, ivec2(x, 0));
}
void write_slot(writeonly highp image2D im, int x, vec4 v) {
    imageStore(im, ivec2(x, 0), v);
}
void main() {
    uint bins[gl_WorkGroupSize.x / 64u];
    for (uint k = 0u; k < CHUNKS; ++k) {
        bins[k] = k + 1u;
    }
    int gx = int(gl_GlobalInvocationID.x);
    vec4 cur = read_slot(p.hist, gx);
    vec4 tag = vec4(float(bins[gl_LocalInvocationIndex / 64u]), float(gl_WorkGroupID.x), float(gl_LocalInvocationID.x), 0.0);
    write_slot(p.hist, gx, cur + tag);
}`
	m256, e256, ok256 := compile_compute(src_256)
	defer destroy(m256)
	if !testing.expectf(t, ok256, "%s", format_errors(e256, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "workgroup_256", m256.spirv)
	}
	testing.expect(t, strings.contains(m256.msl, "template<access oksl_a0>"))
	testing.expect_value(t, m256.threadcount, [3]u32{256, 1, 1})

	slots := make([][4]u16, 512, context.temp_allocator)
	for &s in slots {
		s = {f32_to_f16(7), f32_to_f16(7), f32_to_f16(7), f32_to_f16(7)}
	}
	hpush := u32(0)
	run_compute(&m256.program, slice.to_bytes([]u32{hpush}), {2, 1, 1}, temp_scratch(), {
		images = {{data = slice.to_bytes(slots), width = 512, height = 1, format = .Rgba16f}},
	})
	for wg in 0 ..< 2 {
		for lid in 0 ..< 256 {
			gx := wg * 256 + lid
			want := [4]u16{f32_to_f16(f32(7 + (lid / 64) + 1)), f32_to_f16(f32(7 + wg)), f32_to_f16(f32(7 + lid)), f32_to_f16(7)}
			if slots[gx] != want {
				testing.expectf(t, false, "slot %d: got %v, want %v", gx, slots[gx], want)
				break
			}
		}
	}
}

// Compute & graphics stage diagnostics.
@(test)
test_compute_diagnostics :: proc(t: ^testing.T) {
	expect_code :: proc(t: ^testing.T, src: string, want: Error_Code, opts := Options{profile = .Glsl, stage = .Compute}, loc := #caller_location) {
		m, errs, ok := compile(src, opts)
		defer destroy(m)
		found := false
		for e in errs {
			if e.code == want {
				found = true
				break
			}
		}
		testing.expectf(t, !ok && found, "expected %v for:\n%s\ngot:\n%s", want, src, format_errors(errs, context.temp_allocator), loc = loc)
	}

	// Dialect restrictions.
	expect_code(t, "half4 main(float2 p) { return half4(1); }", .Stage_Unsupported, {profile = .Sksl, stage = .Compute})
	expect_code(t, "void mainImage(out vec4 o, in vec2 p) { o = vec4(1); }", .Stage_Unsupported, {profile = .Shadertoy, stage = .Compute})

	// Workgroup local_size rules.
	expect_code(t, "void main() {}", .Missing_Local_Size)
	expect_code(t, "int n = 4;\nlayout(local_size_x = n) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "const int N = 4;\nlayout(local_size_x = N) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "layout(local_size_x = 4 * 2) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "layout(local_size_x = (8)) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "layout(local_size_x = ~0u) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "layout(local_size_x = -4) in;\nvoid main() {}", .Local_Size_Constant)
	expect_code(t, "layout(local_size_x = 0) in;\nvoid main() {}", .Local_Size_Positive)
	expect_code(t, "layout(local_size_x = 32, local_size_y = 32, local_size_z = 2) in;\nvoid main() {}", .Local_Size_Max)
	expect_code(t, "layout(local_size_x = 8) in;\nlayout(local_size_x = 16) in;\nvoid main() {}", .Local_Size_Conflict)
	// Matching duplicate declaration and uint/hex literals are valid GLSL ES 3.1.
	{
		m, errs, ok := compile_compute("layout(local_size_x = 8u, local_size_y = 0x8) in;\nlayout(local_size_y = 8, local_size_x = 010) in;\nvoid main() {}")
		defer destroy(m)
		testing.expectf(t, ok && m.threadcount == {8, 8, 1}, "%s", format_errors(errs, context.temp_allocator))
	}

	// Stage boundaries: compute rejects graphics features; graphics rejects compute features.
	expect_code(t, "layout(local_size_x = 8) in;\nin vec2 v;\nvoid main() {}", .Compute_Stage_Var)
	expect_code(t, "layout(local_size_x = 8) in;\nout vec4 o;\nvoid main() {}", .Compute_Stage_Var)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { discard; }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nuniform float u;\nvoid main() { float d = dFdx(u); }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nuniform float u;\nvoid main() { float d = fwidth(u); }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { vec4 c = gl_FragCoord; }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { bool f = gl_FrontFacing; }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { gl_SampleMask[0] = 1; }", .Fragment_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { gl_Position = vec4(0); }", .Vertex_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { int v = gl_VertexID; }", .Vertex_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { int i = gl_InstanceID; }", .Vertex_Only)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid main() { gl_WorkGroupSize = uvec3(1u); }", .Is_Const)

	// Implicit-LOD sampling rejected in compute.
	expect_code(t, "layout(local_size_x = 8) in;\nuniform sampler2D s;\nvoid main() { vec4 c = texture(s, vec2(0.5)); }", .Compute_Implicit_Sample)
	expect_code(t, "layout(local_size_x = 8) in;\nuniform sampler2D s;\nvoid main() { vec4 c = texture(s, vec2(0.5), 1.0); }", .Compute_Implicit_Sample)
	expect_code(t, "layout(local_size_x = 8) in;\nuniform sampler2D s;\nvoid main() { vec4 c = textureProj(s, vec3(0.5, 0.5, 1.0)); }", .Unsupported_Texture_Call)

	// Compute-only features rejected in Fragment and Vertex.
	frag_opts := Options{profile = .Glsl, stage = .Fragment}
	vert_opts := Options{profile = .Glsl, stage = .Vertex}
	expect_code(t, "layout(local_size_x = 8) in;\nout vec4 o;\nvoid main() { o = vec4(1); }", .Compute_Only, frag_opts)
	expect_code(t, "out vec4 o;\nvoid main() { o = vec4(float(gl_GlobalInvocationID.x)); }", .Compute_Only, frag_opts)
	expect_code(t, "void main() { gl_Position = vec4(float(gl_LocalInvocationIndex)); }", .Compute_Only, vert_opts)
	expect_code(t, "out vec4 o;\nvoid main() { o = vec4(float(gl_WorkGroupSize.x)); }", .Compute_Only, frag_opts)
	expect_code(t, "push P { layout(rgba8) image2D im; } p;\nout vec4 o;\nvoid main() { o = imageLoad(p.im, ivec2(0)); }", .Compute_Only, frag_opts)
	expect_code(t, "push P { layout(rgba8) image2D im; } p;\nvoid main() { gl_Position = imageLoad(p.im, ivec2(0)); }", .Compute_Only, vert_opts)
	expect_code(t, "push P { float* a; } p;\nout vec4 o;\nvoid main() { o = vec4(p.a[0]); }", .Push_Pointer_Readonly, frag_opts)
	expect_code(t, "push P { writeonly float* a; } p;\nvoid main() { gl_Position = vec4(1); }", .Push_Pointer_Readonly, vert_opts)

	// Pointer & image access qualifiers.
	expect_code(t, "layout(local_size_x = 8) in;\npush P { readonly writeonly uint* a; } p;\nvoid main() {}", .Readonly_Writeonly)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) readonly image2D im; } p;\nvoid main() {}", .Push_Image_Readonly)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid f(readonly writeonly image2D im) {}\nvoid main() {}", .Readonly_Writeonly)

	expect_code(t, "layout(local_size_x = 8) in;\npush P { readonly uint* a; } p;\nvoid main() { p.a[0] = 1u; }", .Read_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { readonly uint* a; } p;\nvoid main() { p.a[0] += 1u; }", .Read_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { readonly uint* a; } p;\nvoid main() { p.a[0]++; }", .Read_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { readonly uint* a; } p;\nvoid f(inout uint x) { x = 1u; }\nvoid main() { f(p.a[0]); }", .Read_Only)

	expect_code(t, "layout(local_size_x = 8) in;\npush P { writeonly uint* a; uint* y; } p;\nvoid main() { p.y[0] = p.a[0]; }", .Write_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { writeonly uint* a; } p;\nvoid main() { p.a[0] += 1u; }", .Write_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { writeonly uint* a; } p;\nvoid main() { ++p.a[0]; }", .Write_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { writeonly uint* a; } p;\nvoid f(inout uint x) { x += 1u; }\nvoid main() { f(p.a[0]); }", .Write_Only)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) writeonly image2D im; vec4* y; } p;\nvoid main() { p.y[0] = imageLoad(p.im, ivec2(0)); }", .Write_Only)

	// Image format and parameter rules.
	expect_code(t, "layout(local_size_x = 8) in;\npush P { image2D im; } p;\nvoid main() {}", .Image_Format_Required)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid f(layout(rgba8) readonly image2D im) {}\nvoid main() {}", .Param_Layout)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba16ui) image2D im; } p;\nvoid main() {}", .Image_Format_Unknown)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) uimage2D im; } p;\nvoid main() {}", .Image_Format_Mismatch)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(r32ui) image2D im; } p;\nvoid main() {}", .Image_Format_Mismatch)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(r32i) uimage2D im; } p;\nvoid main() {}", .Image_Format_Mismatch)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba32f) writeonly image2D im; } p;\nvoid main() {}", .Oplat_Image_Format)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(r32f) writeonly image2D im; } p;\nvoid main() {}", .Oplat_Image_Format)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid f(out uimage2D im) {}\nvoid main() {}", .Image_Out_Param)
	expect_code(t, "layout(local_size_x = 8) in;\nvoid f(inout uimage2D im) {}\nvoid main() {}", .Image_Out_Param)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) writeonly image2D im; } p;\nvoid f(readonly image2D q) {}\nvoid main() { f(p.im); }", .No_Overload)
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) image2D a; layout(rgba16f) image2D b; } p;\nvec4 f(readonly image2D q) { return imageLoad(q, ivec2(0)); }\nvoid main() { vec4 x = f(p.a) + f(p.b); }", .Image_Param_Format)
}

// Regression tests for compute review items (evaluation order & aliasing,
// Odin/scalar vec3[] & struct strides, local_size 64-bit overflow, opaque ?:,
// gl_WorkGroupSize lexical ordering, exact rgba8 imageLoad, MSL parameter
// shadowing & read_write fence, AST record sizes, portable layout-less image
// parameters, and diagnostic nits).
@(test)
test_compute_review_fixes :: proc(t: ^testing.T) {
	// 1. Evaluation order & aliasing (VM + MSL sequencing + oksl_fence).
	alias_src := `#version 310 es
layout(local_size_x = 1) in;
push AliasPush {
    uint* w;
    uvec2* v;
    layout(rgba16f) highp image2D im;
} b;
uint g = 0u;

void setg(out uint dst) {
    g = 3u;
    dst = 77u;
}
vec4 mutate_p(inout ivec2 p) {
    p = ivec2(5, 0);
    return vec4(99.0, 0.0, 0.0, 1.0);
}
uint bump(inout uint x) {
    x += 10u;
    return 3u;
}

void main() {
    uint k = 5u;
    b.w[k] = k++;                      // b.w[5] = 5, k = 6
    b.w[0] = k;

    uint m = 7u;
    b.w[m] += (m = 20u);               // b.w[7] += 20 (was 1) -> 21, m = 20

    g = 1u;
    setg(b.w[g]);                      // b.w[1] = 77 (addressed before setg mutates g=3)

    uint j = 0u;
    b.v[0] = uvec2(10u, 20u);
    b.v[1] = uvec2(30u, 40u);
    b.v[j].y += b.v[j++].x;            // b.v[0].y = 20 + 10 = 30, j = 1
    b.w[2] = j;

    ivec2 p = ivec2(2, 0);
    imageStore(b.im, p, mutate_p(p));  // stores 99 at x=2, not x=5
    b.w[8] = uint(imageLoad(b.im, ivec2(2, 0)).x);
    b.w[9] = uint(imageLoad(b.im, ivec2(5, 0)).x);

    uint q = 10u;
    b.w[10] = q - bump(q);             // 10 - 3 = 7 (LHS=10 snapshotted before bump mutates q=20)
    b.w[11] = q;

    uint r = 4u;
    b.w[12] = max(r, bump(r));         // max(4, 3) = 4 (arg0=4 snapshotted before bump mutates r=14)
    b.w[13] = r;

    b.w[3] = 5u;
    b.w[3] += (b.w[3] = 100u);         // RHS sets b.w[3]=100, then LHS loads 100 + 100 = 200

    uint a[4] = uint[4](1u, 2u, 3u, 4u);
    uint am = 1u;
    a[am] += (am = 2u);                // a[1] = 2 + 2 = 4, am = 2
    b.w[14] = a[1];
    b.w[15] = a[2];

    uint x = 5u;
    x += (x = 100u);                   // RHS sets x=100, then 100 + 100 = 200
    b.w[16] = x;
}`
	ma, ea, oka := compile_compute(alias_src)
	defer destroy(ma)
	if !testing.expectf(t, oka, "%s", format_errors(ea, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "alias_fixes", ma.spirv)
	}
	testing.expect(t, strings.contains(ma.msl, "oksl_fence(tables.img2d_rw["))

	bw := make([]u32, 32, context.temp_allocator)
	bw[7] = 1
	vw := make([]u32, 8, context.temp_allocator)
	imw := make([][4]u16, 8, context.temp_allocator)
	Alias_Push :: struct {
		w:  u64,
		v:  u64,
		im: u32,
	}
	bw_ptr, bw_span := span_of(bw)
	vw_ptr, vw_span := span_of(vw)
	ap := Alias_Push{w = bw_ptr, v = vw_ptr, im = 0}
	run_compute(&ma.program, slice.to_bytes([]Alias_Push{ap}), {1, 1, 1}, temp_scratch(), {
		spans  = {bw_span, vw_span},
		images = {{data = slice.to_bytes(imw), width = 8, height = 1, format = .Rgba16f}},
	})
	testing.expect_value(t, bw[5], u32(5))
	testing.expect_value(t, bw[0], u32(6))
	testing.expect_value(t, bw[7], u32(21))
	testing.expect_value(t, bw[1], u32(77))
	testing.expect_value(t, bw[3], u32(200))
	testing.expect_value(t, vw[0], u32(10))
	testing.expect_value(t, vw[1], u32(30))
	testing.expect_value(t, bw[2], u32(1))
	testing.expect_value(t, imw[2][0], f32_to_f16(99))
	testing.expect_value(t, imw[5][0], u16(0))
	testing.expect_value(t, bw[8], u32(99))
	testing.expect_value(t, bw[9], u32(0))
	testing.expect_value(t, bw[10], u32(7))
	testing.expect_value(t, bw[11], u32(20))
	testing.expect_value(t, bw[12], u32(4))
	testing.expect_value(t, bw[13], u32(14))
	testing.expect_value(t, bw[14], u32(4))
	testing.expect_value(t, bw[15], u32(3))
	testing.expect_value(t, bw[16], u32(200))

	// 2. Oplat scalar/Odin pointer element stride on vec3/ivec3/uvec3 vs structs.
	stride_src := `#version 310 es
layout(local_size_x = 4) in;
struct PackA { vec3 v; float s; };
struct PackB { vec3 a; vec3 b; };
struct Single { vec3 v; };
push StridePush {
    readonly vec3* f3;
    readonly ivec3* i3;
    uvec3* u3;
    readonly PackA* pa;
    readonly PackB* pb;
    readonly Single* sg;
    readonly float* f1;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec3 f = p.f3[i] + p.pa[i].v + p.pb[i].b + p.sg[i].v;
    ivec3 iv = p.i3[i];
    p.u3[i] += uvec3(uint(f.x + p.f1[i]), uint(iv.y), uint(f.z));
}`
	ms, es, oks := compile_compute(stride_src)
	defer destroy(ms)
	if !testing.expectf(t, oks, "%s", format_errors(es, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "oplat_strides", ms.spirv)
	}
	Pack_A :: struct { v: [3]f32, s: f32 }
	Pack_B :: struct { a, b: [3]f32 }
	Single_Rec :: struct { v: [3]f32 }
	testing.expect_value(t, len(ms.structs), 3)
	testing.expect_value(t, ms.structs[0].size, size_of(Pack_A))
	testing.expect_value(t, ms.structs[1].size, size_of(Pack_B))
	testing.expect_value(t, ms.structs[2].size, size_of(Single_Rec))

	b0w := make([][3]f32, 4, context.temp_allocator)
	b1w := make([][3]i32, 4, context.temp_allocator)
	b2w := make([][3]u32, 4, context.temp_allocator)
	b3w := make([]Pack_A, 4, context.temp_allocator)
	b4w := make([]Pack_B, 4, context.temp_allocator)
	b5w := make([]Single_Rec, 4, context.temp_allocator)
	b6w := make([]f32, 4, context.temp_allocator)
	for i in 0 ..< 4 {
		b0w[i] = {f32(i + 1), 0, f32(10 + i)}
		b1w[i] = {0, i32(20 + i), 0}
		b3w[i].v = {2, 0, 0}
		b4w[i].b = {3, 0, 0}
		b5w[i].v = {4, 0, 0}
		b6w[i] = 5
		b2w[i] = {100, 0, 0}
	}
	Stride_Push :: struct {
		f3, i3, u3, pa, pb, sg, f1: u64,
	}
	sp_f3, sn_f3 := span_of(b0w)
	sp_i3, sn_i3 := span_of(b1w)
	sp_u3, sn_u3 := span_of(b2w)
	sp_pa, sn_pa := span_of(b3w)
	sp_pb, sn_pb := span_of(b4w)
	sp_sg, sn_sg := span_of(b5w)
	sp_f1, sn_f1 := span_of(b6w)
	st_push := Stride_Push{f3 = sp_f3, i3 = sp_i3, u3 = sp_u3, pa = sp_pa, pb = sp_pb, sg = sp_sg, f1 = sp_f1}
	run_compute(&ms.program, slice.to_bytes([]Stride_Push{st_push}), {1, 1, 1}, temp_scratch(), {
		spans = {sn_f3, sn_i3, sn_u3, sn_pa, sn_pb, sn_sg, sn_f1},
	})
	for i in 0 ..< 4 {
		testing.expect_value(t, b2w[i], [3]u32{u32(115 + i), u32(20 + i), u32(10 + i)})
	}

	// 6. Exact rgba8 imageLoad for all 256 byte values (0 ulp vs b / 255.0f).
	rgba8_src := `#version 310 es
layout(local_size_x = 64) in;
push R8Push {
    layout(rgba8) highp image2D src;
    writeonly vec4* vals;
} p;
void main() {
    int x = int(gl_GlobalInvocationID.x);
    p.vals[x] = imageLoad(p.src, ivec2(x, 0));
}`
	m8, e8, ok8 := compile_compute(rgba8_src)
	defer destroy(m8)
	if !testing.expectf(t, ok8, "%s", format_errors(e8, context.temp_allocator)) {
		return
	}
	in_bytes := make([]u8, 256, context.temp_allocator)
	for i in 0 ..< 256 {
		in_bytes[i] = u8(i)
	}
	out_f := make([][4]f32, 64, context.temp_allocator)
	R8_Push :: struct {
		src:  u32,
		_pad: u32,
		vals: u64,
	}
	optr, ospan := span_of(out_f)
	r8p := R8_Push{src = 0, vals = optr}
	run_compute(&m8.program, slice.to_bytes([]R8_Push{r8p}), {1, 1, 1}, temp_scratch(), {
		images = {{data = in_bytes, width = 64, height = 1, format = .Rgba8}},
		spans  = {ospan},
	})
	for i in 0 ..< 256 {
		got := out_f[i / 4][i % 4]
		want := f32(i) / f32(255)
		if transmute(u32)got != transmute(u32)want {
			testing.expectf(t, false, "rgba8 byte %d: got 0x%08x, want 0x%08x", i, transmute(u32)got, transmute(u32)want)
			break
		}
	}

	// 7 & 13. MSL parameter shadowing (image + sampler) & chained layout-less image params.
	shadow_src := `#version 310 es
layout(local_size_x = 4) in;
push ShPush {
    texture2D s;
    sampler smp;
    layout(rgba8) highp image2D src;
    layout(rgba16f) highp image2D rw;
    writeonly vec4* o;
} p;

vec4 leaf(readonly highp image2D src, texture2D s, sampler smp, ivec2 coord) {
    return imageLoad(src, coord) + textureLod(s, smp, vec2(0.5), 0.0);
}
vec4 mid(readonly highp image2D src, texture2D s, sampler smp, ivec2 coord) {
    return leaf(src, s, smp, coord);
}
void bump_rw(highp image2D rw, int x) {
    vec4 v = imageLoad(rw, ivec2(x, 0));
    imageStore(rw, ivec2(x, 0), v + vec4(1.0));
}
void main() {
    int x = int(gl_GlobalInvocationID.x);
    bump_rw(p.rw, x);
    p.o[x] = mid(p.src, p.s, p.smp, ivec2(x, 0));
}`
	msh, esh, oksh := compile_compute(shadow_src)
	defer destroy(msh)
	if !testing.expectf(t, oksh, "%s", format_errors(esh, context.temp_allocator)) {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "shadow_and_chain", msh.spirv)
	}
	testing.expect(t, strings.contains(msh.msl, "okp_src_img"))
	testing.expect(t, strings.contains(msh.msl, "oksl_fence(okp_rw_img)"))

	// 3, 4, 5, 13, 15. Diagnostics & single-error guarantees.
	expect_err :: proc(t: ^testing.T, src: string, want: Error_Code, opts := Options{profile = .Glsl, stage = .Compute}, loc := #caller_location) {
		m, errs, ok := compile(src, opts)
		defer destroy(m)
		found := false
		for e in errs {
			if e.code == want {
				found = true
				break
			}
		}
		testing.expectf(t, !ok && found, "expected %v for:\n%s\ngot:\n%s", want, src, format_errors(errs, context.temp_allocator), loc = loc)
	}

	// 3. 64-bit multiplication overflow in local_size.
	expect_err(t, "layout(local_size_x = 2097152, local_size_y = 2097152, local_size_z = 2097152) in;\nvoid main() {}", .Local_Size_Max)
	expect_err(t, "layout(local_size_x = 65536, local_size_y = 65536, local_size_z = 2) in;\nvoid main() {}", .Local_Size_Max)
	expect_err(t, "layout(local_size_x = 1025) in;\nvoid main() {}", .Local_Size_Max)

	// 4. Opaque types (images and samplers) in ?: and function return types rejected.
	expect_err(t, "layout(local_size_x = 4) in;\npush P { uint c; layout(rgba8) image2D a; layout(rgba8) image2D b; } p;\nvoid main() { vec4 v = imageLoad((p.c != 0u) ? p.a : p.b, ivec2(0)); }", .Opaque_Ternary)
	expect_err(t, "precision highp float;\nuniform bool c;\nuniform sampler2D a;\nuniform sampler2D b;\nout vec4 o;\nvoid main() { o = texture(c ? a : b, vec2(0.5)); }", .Opaque_Ternary, {profile = .Glsl, stage = .Fragment})
	expect_err(t, "layout(local_size_x = 4) in;\npush P { layout(rgba16f) image2D a; } p;\nimage2D get() { return p.a; }\nvoid main() { imageStore(get(), ivec2(0), vec4(1)); }", .Opaque_Return)
	expect_err(t, "precision highp float;\nuniform sampler2D s;\nsampler2D get() { return s; }\nout vec4 o;\nvoid main() { o = texture(get(), vec2(0.5)); }", .Opaque_Return, {profile = .Glsl, stage = .Fragment})

	// 5. gl_WorkGroupSize referenced before layout(local_size_*) in;.
	expect_err(t, "const uint N = gl_WorkGroupSize.x;\nlayout(local_size_x = 8) in;\nvoid main() {}", .Work_Group_Size_Before_Decl)
	expect_err(t, "uint f() { return gl_WorkGroupSize.x; }\nlayout(local_size_x = 8) in;\nvoid main() {}", .Work_Group_Size_Before_Decl)

	// 13. Missing format on push image fires once.
	{
		m, errs, ok := compile_compute("layout(local_size_x = 4) in;\npush P { image2D im; } p;\nvoid main() {}")
		defer destroy(m)
		testing.expect(t, !ok && len(errs) == 1 && errs[0].code == .Image_Format_Required)
	}

	// 15. Misleading diagnostics & AST record size bounds.
	expect_err(t, "layout(local_size_x = 1) in;\nlayout(local_size_x = 8) in;\nvoid main() {}", .Local_Size_Conflict)
	expect_err(t, "precision highp float;\nlayout(early_fragment_tests) in;\nout vec4 o;\nvoid main() { o = vec4(1); }", .Image_Format_Unknown, {profile = .Glsl, stage = .Fragment})
	{
		for tc in ([][2]string {
			{"image2D", "can only be declared in a push block or as a function parameter"},
			{"iimage2D", "can only be declared in a push block or as a function parameter"},
			{"uimage2D", "can only be declared in a push block or as a function parameter"},
		}) {
			m, errs, ok := compile_compute(fmt.tprintf("layout(local_size_x = 4) in;\nvoid main() {{ %s x; }}", tc[0]))
			defer destroy(m)
			msg := format_errors(errs, context.temp_allocator)
			testing.expectf(t, !ok && strings.contains(msg, tc[1]), "expected %q in %q", tc[1], msg)
		}
	}

	testing.expect(t, size_of(Var_Decl) <= 64)
	testing.expect(t, size_of(Param) <= 48)
	testing.expect(t, size_of(Top) <= 24)
}

@(test)
test_compute_round2_fixes :: proc(t: ^testing.T) {
	expect_code :: proc(t: ^testing.T, body: string, code: Error_Code, opts := Options{profile = .Glsl, stage = .Compute}, loc := #caller_location) {
		m, errs, ok := compile(fmt.tprintf("#version 310 es\n%s", body), opts)
		defer destroy(m)
		testing.expect(t, !ok && len(errs) > 0, loc = loc)
		if len(errs) > 0 {
			testing.expect_value(t, errs[0].code, code, loc = loc)
		}
	}
	// Every declared MSL temporary `_tN = {};` in oksl_main must be assigned `(_tN = `
	// in the emitted body (regression test for dropped `pre` wrappers in constructors
	// and built-in calls), and C++14 unsequenced forms must be sequenced.
	src_bytes, rerr := os.read_entire_file("testdata/eval_order.comp", context.temp_allocator)
	testing.expect(t, rerr == nil)
	if rerr != nil {
		return
	}
	m, errs, ok := compile(string(src_bytes), {profile = .Glsl, stage = .Compute})
	defer destroy(m)
	testing.expectf(t, ok, "eval_order.comp failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	if have_spirv_val() {
		expect_valid_spirv(t, "eval_order.comp", m.spirv)
	}

	main_pos := strings.index(m.msl, "void ok_main(")
	testing.expect(t, main_pos >= 0)
	if main_pos >= 0 {
		rest_msl := m.msl[main_pos:]
		end_fn := strings.index(rest_msl, "\n}\n")
		fn_msl := rest_msl[:end_fn] if end_fn >= 0 else rest_msl
		temp_count := 0
		for line in strings.split_lines(fn_msl, context.temp_allocator) {
			trimmed := strings.trim_space(line)
			if ix := strings.index(trimmed, " _t"); ix >= 0 && strings.has_suffix(trimmed, " = {};") {
				rest := trimmed[ix + 1:]
				eq := strings.index(rest, " = {};")
				tname := rest[:eq]
				assign_pat := fmt.tprintf("(%s = ", tname)
				testing.expectf(t, strings.contains(fn_msl, assign_pat), "MSL temporary %s declared but never assigned in ok_main", tname)
				temp_count += 1
			}
		}
		testing.expect(t, temp_count >= 10)
		// C++14 sequencing checks:
		// - binary LHS write sequenced before RHS
		testing.expect(t, !strings.contains(fn_msl, "((ok_s = ") || !strings.contains(fn_msl, ") + uint2(ok_s"))
		// - nested subscript side effect sequenced
		testing.expect(t, !strings.contains(fn_msl, "ok_mat[(ok_mi++)][ok_mi]"))
		// - built-in and constructor sequencing when argument 0 writes (`max(bump(e1), e1)`, `uvec2(bump(e2), e2)`, `Pair(ce++, ce)`)
		testing.expect(t, !strings.contains(fn_msl, ", ok_e1)") && strings.contains(fn_msl, " = ok_e1)"))
		testing.expect(t, !strings.contains(fn_msl, ", ok_e2)") && strings.contains(fn_msl, " = ok_e2)"))
		testing.expect(t, !strings.contains(fn_msl, ", ok_ce}") && strings.contains(fn_msl, " = ok_ce)"))
		// - `=` sequencing (`eq_x = eq_x++`) and indexed `=` rvalue tail (`(ok_eq_v[_tX] = _tY), _tY)`)
		testing.expect(t, !strings.contains(fn_msl, "(ok_eq_x = (ok_eq_x++))"))
		eq_ix := strings.index(fn_msl, "(ok_eq_v[")
		testing.expect(t, eq_ix >= 0)
		if eq_ix >= 0 {
			after_eq := fn_msl[eq_ix:]
			close_ix := strings.index(after_eq, "))")
			testing.expect(t, close_ix > 0 && strings.contains(after_eq[:close_ix], "), _t"))
		}
		// - pre-write and post-write oksl_fence on imageStore, with arguments hoisted into temporaries before pre-write fence
		testing.expect(t, strings.contains(m.msl, "(oksl_fence(tables.img2d_rw[(u.ok_rw_img) & 0xFFFFu].t), tables.img2d_rw[(u.ok_rw_img) & 0xFFFFu].t.write(_t"))
		testing.expect(t, strings.contains(m.msl, "), oksl_fence(tables.img2d_rw[(u.ok_rw_img) & 0xFFFFu].t))"))
		// - void `?:` casts both arms to `(void)` so an out/inout arm compiles opposite a void arm in Metal
		testing.expect(t, strings.contains(fn_msl, "? (void)((_t"))
		testing.expect(t, strings.contains(fn_msl, ") : (void)ok_nop_void("))
	}

	// Execute eval_order.comp on CPU and verify exact results across all 16 invocations.
	buf := make([]u32, 320, context.temp_allocator)
	img_bytes := make([]u8, 32 * 16 * 4, context.temp_allocator)
	img := Storage_Image{
		data   = img_bytes,
		width  = 32,
		height = 16,
		format = .Rgba8,
	}
	Eval_Push :: struct {
		w:        u64,
		rw_img:   u32,
		_pad:     u32,
		uMatArr0: [4]f32,
		uMatArr1: [4]f32,
	}
	bptr, bspan := span_of(buf)
	epush := Eval_Push{w = bptr, rw_img = 0, uMatArr0 = {1, 2, 3, 4}, uMatArr1 = {5, 6, 7, 8}}
	run_compute(&m.program, slice.to_bytes([]Eval_Push{epush}), {1, 1, 1}, temp_scratch(), {
		spans  = {bspan},
		images = {img},
	})
	for gy in u32(0) ..< 4 {
		for gx in u32(0) ..< 4 {
			id := gy * 4 + gx
			base := id * 18
			seed := id + 2
			testing.expect_value(t, buf[base + 0], max(seed, u32(1)) * 100 + (seed + 10))
			testing.expect_value(t, buf[base + 1], (seed + 3) * 100 + 1 + (seed + 13))
			testing.expect_value(t, buf[base + 2], (seed + 5) * 100 + (seed + 15))
			testing.expect_value(t, buf[base + 3], (seed + 1) * 10000 + (seed + 2) * 100 + 1)
			testing.expect_value(t, buf[base + 4], (seed + 9) * 2)
			testing.expect_value(t, buf[base + 5], (seed + 10) * 10000 + 1 * 100 + (seed + 11))
			testing.expect_value(t, buf[base + 6], (seed + 4) * 1000 + 1 * 100 + (seed + 6) * 10 + 1)
			// snap_inout(x, x = seed + 20u): old a is seed, b is seed + 20, final x is 2*seed + 20.
			want_sr := seed * 100 + (seed + 20)
			testing.expect_value(t, buf[base + 7], want_sr * 100 + (2 * seed + 20))
			// mat[mi++][mi]: mat[0][1] = seed + 2, final mi = 1.
			testing.expect_value(t, buf[base + 8], (seed + 2) * 10 + 1)
			tx, ty_c := int(gx) * 7, int(gy) * 4
			w1 := 1 + seed * 10
			w2 := u32(tx + 2) + 1 + seed
			testing.expect_value(t, buf[base + 9], w1 * 1000 + w2)
			testing.expect_value(t, img_bytes[(ty_c * 32 + tx) * 4], u8(w1 & 255))
			testing.expect_value(t, img_bytes[((ty_c + 2) * 32 + (tx + 2)) * 4], u8(w2 & 255))
			ip_end_x, ip_end_y := tx + 1, ty_c + 1
			ip2_end_x, ip2_end_y := tx + 3, ty_c + 1
			testing.expect_value(t, buf[base + 10], u32(ip_end_x * 100 + ip_end_y * 10 + ip2_end_x + ip2_end_y))
			// u3 = (1, 1, 11) -> 121; carr = (1, 2, 3) -> 123; cc = 12; cp = (1, 2) -> 12.
			testing.expect_value(t, buf[base + 11], u32(121 * 1000 + 123 + 12 + 12))
			// inout order: two(3, 7) = 37 across swizzle, static/dynamic array, and buffer; two(c, two(c, 5)) = 45, c = 45.
			testing.expect_value(t, buf[base + 12], u32(3737))
			testing.expect_value(t, buf[base + 13], u32(3737))
			testing.expect_value(t, buf[base + 14], u32(4545))
			war_acc := u32(0)
			for wi in u32(0) ..< 4 {
				war_acc = war_acc * 10 + ((seed + wi * 13) % 10)
			}
			testing.expect_value(t, img_bytes[((ty_c + 1) * 32 + (tx + 3)) * 4], u8((seed + 52) & 255))
			testing.expect_value(t, buf[base + 15], war_acc * 1000 + 115)
			// uMatArr[0][1].y = 4 -> 40; uMatArr[1][1].x = 7 -> 70; mn = 1, mr = 0 -> 4080.
			testing.expect_value(t, buf[base + 16], u32(4080))
			vt_want := (seed + 5) if (id & 1) == 0 else (seed + 6)
			vf_want := ((seed + 11) if (id & 2) == 0 else (seed + 22)) + (30 if (id & 1) == 0 else 0)
			testing.expect_value(t, img_bytes[(ty_c * 32 + (tx + 4)) * 4], u8(vt_want & 255))
			testing.expect_value(t, buf[base + 17], vt_want * 100 + vf_want)
		}
	}

	// Fragment inout argument evaluation order (JIT and interpreter must both give 37, 37, 45, 45).
	{
		fsrc := `#version 300 es
precision highp float;
precision highp int;
out vec4 o;
uint two(inout uint x, uint y) { x = x * 10u + y; return x; }
void main() {
    uint q = 3u;
    uint r0 = two(q, (q = 7u));
    uint arr[2] = uint[2](0u, 3u);
    uint i = uint(gl_FragCoord.x) & 1u | 1u;
    uint r1 = two(arr[i], (arr[1] = 7u));
    uint c = 2u;
    uint r2 = two(c, two(c, 5u));
    o = vec4(float(r0), float(r1), float(r2), float(c));
}`
		fm, ferrs, fok := compile_glsl(fsrc)
		defer destroy(fm)
		testing.expectf(t, fok, "inout.frag failed:\n%s", format_errors(ferrs, context.temp_allocator))
		if fok {
			px := make([][4]f32, 16, context.temp_allocator)
			run_f32(&fm.program, nil, 4, 4, px, temp_scratch())
			testing.expect_value(t, px[0], [4]f32{37, 37, 45, 45})
		}
	}

	// GLSL ES 3.10 §4.4.1.1: multiple local_size_* declarations must specify the
	// exact same set of axes with the exact same values.
	{
		for tc in ([][2]string {
			{"layout(local_size_x = 8) in;\nlayout(local_size_y = 4) in;\nvoid main() {}", "without local_size_x"},
			{"layout(local_size_x = 8) in;\nlayout(local_size_x = 8, local_size_y = 4) in;\nvoid main() {}", "with local_size_y"},
			{"layout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8) in;\nvoid main() {}", "without local_size_y"},
			{"layout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;\nvoid main() {}", "with local_size_z"},
		}) {
			rm, rerrs, rok := compile(fmt.tprintf("#version 310 es\n%s", tc[0]), {profile = .Glsl, stage = .Compute})
			defer destroy(rm)
			testing.expect(t, !rok && len(rerrs) > 0 && rerrs[0].code == .Local_Size_Redeclared)
			if len(rerrs) > 0 {
				msg := format_errors(rerrs, context.temp_allocator)
				testing.expectf(t, strings.contains(msg, tc[1]), "expected %q in %q", tc[1], msg)
			}
		}
		expect_code(t, "layout(local_size_x = 8) in;\nlayout(local_size_x = 16) in;\nvoid main() {}", .Local_Size_Conflict, {profile = .Glsl, stage = .Compute})
		expect_code(t, "layout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8, local_size_y = 2) in;\nvoid main() {}", .Local_Size_Conflict, {profile = .Glsl, stage = .Compute})
		expect_code(t, "layout(local_size_x = 8) in;\nlayout(local_size_y = 2, local_size_x = 4) in;\nvoid main() {}", .Local_Size_Conflict, {profile = .Glsl, stage = .Compute})
		expect_code(t, "layout(local_size_x = 8, local_size_x = 4) in;\nvoid main() {}", .Local_Size_Conflict, {profile = .Glsl, stage = .Compute})
		// Non-literal expressions and invalid/out-of-range literals rejected in local_size_* (§4.4.1.1 / §4.1.3), while `8u` and `0x8` succeed.
		for bad_ls in ([]string {
			"const int N = 4;\nlayout(local_size_x = N) in;\nvoid main() {}",
			"layout(local_size_x = 4 * 2) in;\nvoid main() {}",
			"layout(local_size_x = (8)) in;\nvoid main() {}",
			"layout(local_size_x = ~0u) in;\nvoid main() {}",
		}) {
			lm, lerrs, lok := compile(fmt.tprintf("#version 310 es\n%s", bad_ls), {profile = .Glsl, stage = .Compute})
			defer destroy(lm)
			testing.expect(t, !lok && len(lerrs) > 0 && lerrs[0].code == .Local_Size_Constant)
		}
		for bad_lit in ([]string {
			"layout(local_size_x = 4294967304) in;\nvoid main() {}",
			"layout(local_size_x = 4294967296u) in;\nvoid main() {}",
			"layout(local_size_x = 0x100000008) in;\nvoid main() {}",
			"layout(local_size_x = 08) in;\nvoid main() {}",
			"layout(local_size_x = 0x) in;\nvoid main() {}",
		}) {
			lm, lerrs, lok := compile(fmt.tprintf("#version 310 es\n%s", bad_lit), {profile = .Glsl, stage = .Compute})
			defer destroy(lm)
			testing.expectf(t, !lok && len(lerrs) > 0 && lerrs[0].code == .Invalid_Int_Literal, "expected Invalid_Int_Literal on %q, got %v", bad_lit, lerrs)
		}
		// Offending axis positions on cross-declaration errors, and no cascading redeclaration error after a bad value.
		{
			pm1, perrs1, pok1 := compile("#version 310 es\nlayout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8, local_size_y = 2) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
			defer destroy(pm1)
			pmsg1 := format_errors(perrs1, context.temp_allocator)
			testing.expectf(t, !pok1 && strings.contains(pmsg1, "3:26: local_size_y is already declared as 4 (got 2)"), "got %q", pmsg1)

			pm2, perrs2, pok2 := compile("#version 310 es\nlayout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8, local_size_y = 4, local_size_z = 2) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
			defer destroy(pm2)
			pmsg2 := format_errors(perrs2, context.temp_allocator)
			testing.expectf(t, !pok2 && strings.contains(pmsg2, "3:44: workgroup size redeclared with local_size_z"), "got %q", pmsg2)

			dm1, derrs1, dok1 := compile("#version 310 es\nlayout(local_size_x = 8, local_size_y = 4) in;\nlayout(local_size_x = 8, local_size_y = 0) in;\nvoid main() { uint k = gl_WorkGroupSize.x; }", {profile = .Glsl, stage = .Compute})
			defer destroy(dm1)
			testing.expectf(t, !dok1 && len(derrs1) == 1 && derrs1[0].code == .Local_Size_Positive, "expected 1 Local_Size_Positive error, got %d: %s", len(derrs1), format_errors(derrs1, context.temp_allocator))

			dm2, derrs2, dok2 := compile("#version 310 es\nlayout(local_size_x = 2000) in;\nlayout(local_size_x = 8) in;\nvoid main() { uint k = gl_WorkGroupSize.x; }", {profile = .Glsl, stage = .Compute})
			defer destroy(dm2)
			testing.expectf(t, !dok2 && len(derrs2) == 1 && derrs2[0].code == .Local_Size_Max, "expected 1 Local_Size_Max error, got %d: %s", len(derrs2), format_errors(derrs2, context.temp_allocator))
		}
		{
			sm, serrs, sok := compile("#version 310 es\nlayout(local_size_x = 8u, local_size_y = 0x2) in;\nlayout(local_size_y = 2, local_size_x = 8) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
			defer destroy(sm)
			testing.expectf(t, sok, "identical repeat local_size failed:\n%s", format_errors(serrs, context.temp_allocator))
			if sok {
				testing.expect_value(t, sm.threadcount, [3]u32{8, 2, 1})
			}
		}
	}

	// Default block layout qualifiers: accept only packing and matrix-order qualifiers, and require commas in layout(...).
	{
		dm, derrs, dok := compile(
			"#version 310 es\nlayout(std140) buffer;\nlayout(std430) buffer;\nlayout(column_major) buffer;\nlayout(row_major) uniform;\nlayout(std140) uniform;\nlayout(local_size_x = 8) in;\nvoid main() {}",
			{profile = .Glsl, stage = .Compute},
		)
		defer destroy(dm)
		testing.expectf(t, dok, "default buffer layout failed:\n%s", format_errors(derrs, context.temp_allocator))
		dfm, dferrs, dfok := compile(
			"#version 310 es\nprecision highp float;\nlayout(std430) buffer;\nlayout(std140) uniform;\nout vec4 o;\nvoid main() { o = vec4(1.0); }",
			{profile = .Glsl, stage = .Fragment},
		)
		defer destroy(dfm)
		testing.expectf(t, dfok, "fragment default buffer layout failed:\n%s", format_errors(dferrs, context.temp_allocator))
		for bad_dl in ([]string {
			"layout(std430, binding = 2) buffer;",
			"layout(std430, set = 1) buffer;",
			"layout(std430) coherent buffer;",
			"layout(std430) volatile buffer;",
			"layout(std430) restrict buffer;",
			"layout(std430) readonly buffer;",
			"layout(std430) writeonly buffer;",
			"layout() buffer;",
			"layout(std430,) buffer;",
			"layout(,std430) buffer;",
			"layout(std430) highp buffer;",
			"layout(std430) const buffer;",
			"layout(scalar) buffer;",
			"layout(rgba8) buffer;",
			"layout(location = 2) buffer;",
			"layout(local_size_y = 2) buffer;",
			"layout(foo) buffer;",
			"layout(binding = 2) uniform;",
			"layout(std430) uniform;",
			"layout() uniform;",
			"layout(std430 row_major) buffer;",
			"layout(std430 set = 1 binding = 0) buffer B2 { uint w[]; } b2;",
		}) {
			bm, _, bok := compile(fmt.tprintf("#version 310 es\nlayout(local_size_x = 1) in;\n%s\nvoid main() {}", bad_dl), {profile = .Glsl, stage = .Compute})
			defer destroy(bm)
			testing.expectf(t, !bok, "expected invalid default layout %q to fail", bad_dl)
		}
		{
			ncm, ncerrs, ncok := compile("#version 310 es\nlayout(local_size_x = 8 local_size_y = 4) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
			defer destroy(ncm)
			ncmsg := format_errors(ncerrs, context.temp_allocator)
			testing.expectf(t, !ncok && len(ncerrs) > 0 && ncerrs[0].code == .Expected && strings.contains(ncmsg, "expected ','"), "got %q", ncmsg)
		}
		for bad_frag_dl in ([]string {
			"layout(std430) flat buffer;",
			"layout(std430) in buffer;",
			"layout(std430) out buffer;",
		}) {
			bfm, _, bfok := compile(fmt.tprintf("#version 310 es\nprecision highp float;\n%s\nout vec4 o;\nvoid main() {{ o = vec4(1.0); }}", bad_frag_dl), {profile = .Glsl, stage = .Fragment})
			defer destroy(bfm)
			testing.expectf(t, !bfok, "expected invalid fragment default layout %q to fail", bad_frag_dl)
		}
	}

	// Item 10c: imageStore rejects mismatched texel base types (`ivec4`/`uvec4` into float image).
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba16f) image2D im; } p;\nvoid main() { imageStore(p.im, ivec2(0), ivec4(7)); }", .No_Overload, {profile = .Glsl, stage = .Compute})
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba16f) image2D im; } p;\nvoid main() { imageStore(p.im, ivec2(0), uvec4(7u)); }", .No_Overload, {profile = .Glsl, stage = .Compute})
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) image2D im; } p;\nvoid main() { imageStore(p.im, ivec2(0), ivec4(7)); }", .No_Overload, {profile = .Glsl, stage = .Compute})
	expect_code(t, "layout(local_size_x = 8) in;\npush P { layout(rgba8) image2D im; } p;\nvoid main() { imageStore(p.im, ivec2(0), uvec4(7u)); }", .No_Overload, {profile = .Glsl, stage = .Compute})

	// Non-push helper struct alongside a push pointer still populates Module.structs cleanly.
	{
		helper_src := `
#version 310 es
layout(local_size_x = 1) in;
struct LocalOnly {
    mat2 m;
    bool flag;
    float arr[2];
};
struct BufElem {
    vec3 a;
    uint b;
};
push B { BufElem* items; } b;
void main() {
    LocalOnly loc = LocalOnly(mat2(1.0), true, float[2](2.0, 3.0));
    if (loc.flag) {
        b.items[0] = BufElem(vec3(loc.arr[0], loc.arr[1], loc.m[0][0]), 7u);
    }
}`
		hm, herrs, hok := compile(helper_src, {profile = .Glsl, stage = .Compute})
		defer destroy(hm)
		testing.expectf(t, hok, "helper struct shader failed:\n%s", format_errors(herrs, context.temp_allocator))
		if hok {
			testing.expect_value(t, len(hm.structs), 2)
			testing.expect_value(t, hm.structs[0].fields[0].offset, 0)
			testing.expect_value(t, hm.structs[0].fields[1].offset, 16)
			testing.expect_value(t, hm.structs[0].fields[2].offset, 20)
			testing.expect_value(t, hm.structs[1].fields[0].offset, 0)
			testing.expect_value(t, hm.structs[1].fields[1].offset, 12)
		}
	}

	// Single-struct buffer shader (0-based Type.strukt == 0) populates Module.structs[0].
	{
		psrc, perr := os.read_entire_file("testdata/particles.comp", context.temp_allocator)
		testing.expect(t, perr == nil)
		if perr == nil {
			pm, _, pok := compile(string(psrc), {profile = .Glsl, stage = .Compute})
			defer destroy(pm)
			testing.expect(t, pok && len(pm.structs) == 1 && len(pm.structs[0].fields) == 4)
			if pok && len(pm.structs) == 1 && len(pm.structs[0].fields) == 4 {
				testing.expect_value(t, pm.structs[0].fields[0].offset, 0)
				testing.expect_value(t, pm.structs[0].fields[1].offset, 12)
				testing.expect_value(t, pm.structs[0].fields[2].offset, 16)
				testing.expect_value(t, pm.structs[0].fields[3].offset, 28)
			}
		}
	}
}

@(test)
test_compute_ensure :: proc(t: ^testing.T) {
	// `ensure` in run_compute stays active even when built with `-disable-assert`.
	m, _, ok := compile(
		"#version 310 es\nlayout(local_size_x = 4) in;\npush E { layout(rgba8) writeonly image2D dst; } p;\nvoid main() { imageStore(p.dst, ivec2(0), vec4(1.0)); }",
		{profile = .Glsl, stage = .Compute},
	)
	testing.cleanup(t, proc(p: rawptr) { destroy((^Module)(p)) }, m)
	testing.expect(t, ok)
	if !ok {
		return
	}
	tiny := make([]u8, 4, context.temp_allocator)
	epush := u32(0)
	testing.expect_assert_message(t, "oksl: Storage_Image.data is too small for width, height and stride")
	run_compute(&m.program, slice.to_bytes([]u32{epush}), {1, 1, 1}, temp_scratch(), {
		images = {{data = tiny, width = 8, height = 8, format = .Rgba8}},
	})
}

@(test)
test_compute_round3_fixes :: proc(t: ^testing.T) {
	has_member_decorations :: proc(spv: []u32) -> (col_major, mat_stride: bool) {
		i := 5
		for i < len(spv) {
			wc := int(spv[i] >> 16)
			op := Op(spv[i] & 0xffff)
			if wc <= 0 || i + wc > len(spv) {
				break
			}
			if op == .Member_Decorate && wc >= 4 {
				if spv[i + 3] == DEC_COL_MAJOR {
					col_major = true
				} else if spv[i + 3] == DEC_MATRIX_STRIDE && wc >= 5 && spv[i + 4] == 16 {
					mat_stride = true
				}
			}
			i += wc
		}
		return
	}

	// 1. Uniform / push matrix arrays emit ColMajor and MatrixStride in SPIR-V across all stages.
	for tc in ([]struct {
		name:  string,
		stage: Stage,
		src:   string,
	} {
		{"um_comp", .Compute, "#version 310 es\nlayout(local_size_x = 1) in;\npush P { vec4* w; mat4 bones[1]; } b;\nvoid main() { b.w[0] = b.bones[0] * vec4(1.0) + b.bones[0][3]; }"},
		{"um_frag", .Fragment, "#version 300 es\nprecision highp float;\nuniform mat4 um[2];\nuniform float k;\nout vec4 o;\nvoid main() { int n = int(k); o = um[n] * vec4(1.0) + um[1][2]; }"},
		{"um_vert", .Vertex, "#version 300 es\nuniform mat4 bones[4];\nvoid main() { vec4 pos = vec4(float(gl_VertexID), 0.0, 0.0, 1.0); gl_Position = bones[gl_VertexID & 3] * pos + bones[1][2]; }"},
	}) {
		um, uerrs, uok := compile(tc.src, {profile = .Glsl, stage = tc.stage})
		defer destroy(um)
		testing.expectf(t, uok, "%s failed:\n%s", tc.name, format_errors(uerrs, context.temp_allocator))
		if uok {
			cm, ms := has_member_decorations(um.spirv)
			testing.expectf(t, cm && ms, "%s missing ColMajor (%v) or MatrixStride (%v)", tc.name, cm, ms)
			if have_spirv_val() {
				expect_valid_spirv(t, tc.name, um.spirv)
			}
		}
	}

	// 3. `?:` with void arms (imageStore in compute, and void user functions in fragment).
	{
		vt_comp := `#version 310 es
layout(local_size_x = 1) in;
push VtPush {
    uint* w;
    layout(rgba16f) highp image2D im;
} b;
void main() {
    uint k = 1u;
    k > 0u ? imageStore(b.im, ivec2(0, 1), vec4(5.0)) : imageStore(b.im, ivec2(0, 1), vec4(6.0));
    b.w[0] = uint(imageLoad(b.im, ivec2(0, 1)).x);
}`
		vm, verrs, vok := compile(vt_comp, {profile = .Glsl, stage = .Compute})
		defer destroy(vm)
		testing.expectf(t, vok, "vt_comp failed:\n%s", format_errors(verrs, context.temp_allocator))
		if vok {
			void_id: u32
			has_void_phi := false
			for i := 5; i < len(vm.spirv); {
				wc := int(vm.spirv[i] >> 16)
				op := Op(vm.spirv[i] & 0xffff)
				if wc <= 0 || i + wc > len(vm.spirv) {
					break
				}
				if op == .Type_Void && wc >= 2 {
					void_id = vm.spirv[i + 1]
				} else if op == .Phi && wc >= 3 && vm.spirv[i + 1] == void_id {
					has_void_phi = true
				}
				i += wc
			}
			testing.expect(t, !has_void_phi)
			if have_spirv_val() {
				expect_valid_spirv(t, "vt_comp", vm.spirv)
			}
			bw := make([]u32, 4, context.temp_allocator)
			imw := make([][4]u16, 16, context.temp_allocator)
			Vt_Push :: struct {
				w:  u64,
				im: u32,
			}
			bw_ptr, bw_span := span_of(bw)
			vtp := Vt_Push{w = bw_ptr, im = 0}
			run_compute(&vm.program, slice.to_bytes([]Vt_Push{vtp}), {1, 1, 1}, temp_scratch(), {
				spans  = {bw_span},
				images = {{data = slice.to_bytes(imw), width = 4, height = 4, format = .Rgba16f}},
			})
			testing.expect_value(t, bw[0], u32(5))
		}

		vt_frag := `#version 300 es
precision highp float;
out vec4 o;
float g;
void f() { g = 1.0; }
void h() { g = 2.0; }
void main() { g = 0.0; gl_FragCoord.x > 2.0 ? f() : h(); o = vec4(g); }`
		fm, ferrs, fok := compile_glsl(vt_frag)
		defer destroy(fm)
		testing.expectf(t, fok, "vt_frag failed:\n%s", format_errors(ferrs, context.temp_allocator))
		if fok {
			if have_spirv_val() {
				expect_valid_spirv(t, "vt_frag", fm.spirv)
			}
			px := make([][4]f32, 16, context.temp_allocator)
			run_f32(&fm.program, nil, 4, 4, px, temp_scratch())
			testing.expect_value(t, px[0][0], f32(2.0)) // x = 0.5 <= 2.0 -> h()
			testing.expect_value(t, px[1][0], f32(2.0)) // x = 1.5 <= 2.0 -> h()
			testing.expect_value(t, px[2][0], f32(1.0)) // x = 2.5 >  2.0 -> f()
			testing.expect_value(t, px[3][0], f32(1.0)) // x = 3.5 >  2.0 -> f()
		}
	}

	// 4. testdata/image_war.comp compiles cleanly, fences before and after write, and matches accumulator.
	{
		wsrc, werr := os.read_entire_file("testdata/image_war.comp", context.temp_allocator)
		testing.expect(t, werr == nil)
		if werr == nil {
			wm, werrs, wok := compile(string(wsrc), {profile = .Glsl, stage = .Compute})
			defer destroy(wm)
			testing.expectf(t, wok, "image_war.comp failed:\n%s", format_errors(werrs, context.temp_allocator))
			if wok {
				if have_spirv_val() {
					expect_valid_spirv(t, "image_war.comp", wm.spirv)
				}
				testing.expect(t, strings.contains(wm.msl, "(oksl_fence(tables.img2d_rw[(u.ok_ui) & 0xFFFFu].t), tables.img2d_rw[(u.ok_ui) & 0xFFFFu].t.write(_t"))
				testing.expect(t, strings.contains(wm.msl, "), oksl_fence(tables.img2d_rw[(u.ok_ui) & 0xFFFFu].t))"))
				im_bytes := make([]u8, 16 * 16 * 4, context.temp_allocator)
				bw := make([]u32, 16 * 16, context.temp_allocator)
				War_Push :: struct {
					ui:   u32,
					_pad: u32,
					w:    u64,
				}
				bw_ptr, bw_span := span_of(bw)
				wp := War_Push{ui = 0, w = bw_ptr}
				run_compute(&wm.program, slice.to_bytes([]War_Push{wp}), {2, 2, 1}, temp_scratch(), {
					spans  = {bw_span},
					images = {{data = im_bytes, width = 16, height = 16, format = .Rgba8}},
				})
				want_acc := u32(0)
				for k in u32(0) ..< 16 {
					want_acc = want_acc * 31 + ((k * 7 + 1) & 255)
				}
				testing.expect_value(t, bw[0], want_acc)
				testing.expect_value(t, bw[255], want_acc)
				testing.expect_value(t, im_bytes[255 * 4], u8((15 * 7 + 1) & 255))
			}
		}
	}

	// 7. Inline read-modify-write `imageStore(tex, p, imageLoad(tex, p) + ...)` with NO `may_write`
	// argument hoists `tex.read(...)` into a temporary BEFORE `(oksl_fence(tex), tex.write(_t...))`.
	{
		inc_src := `#version 310 es
layout(local_size_x = 1) in;
push IncPush { layout(rgba16f) highp image2D im; } p;
void incf(highp image2D tex, ivec2 c) {
    imageStore(tex, c, imageLoad(tex, c) + vec4(1.0));
}
void main() {
    incf(p.im, ivec2(0));
}`
		im_m, im_errs, im_ok := compile(inc_src, {profile = .Glsl, stage = .Compute})
		defer destroy(im_m)
		testing.expectf(t, im_ok, "incf failed:\n%s", format_errors(im_errs, context.temp_allocator))
		if im_ok {
			fn_pos := strings.index(im_m.msl, "void ok_incf(")
			testing.expect(t, fn_pos >= 0)
			if fn_pos >= 0 {
				rest := im_m.msl[fn_pos:]
				end := strings.index(rest, "\n}\n")
				body := rest[:end] if end >= 0 else rest
				read_pos := strings.index(body, "okp_tex_img.read(")
				fence_write_pos := strings.index(body, "(oksl_fence(okp_tex_img), okp_tex_img.write(_t")
				testing.expectf(t, read_pos >= 0 && fence_write_pos > read_pos, "expected read hoisted before pre-write fence in:\n%s", body)
			}
		}
	}
}

@(test)
test_int32_const_fold_and_literals :: proc(t: ^testing.T) {
	run_words :: proc(t: ^testing.T, src: string, n_words: int, loc := #caller_location) -> ([]u32, ^Module) {
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute})
		testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator), loc = loc)
		if !ok {
			destroy(m)
			return nil, nil
		}
		if have_spirv_val() {
			expect_valid_spirv(t, "int32_cf", m.spirv, loc = loc)
		}
		words := make([]u32, n_words, context.temp_allocator)
		wptr, wspan := span_of(words)
		run_compute(&m.program, slice.to_bytes([]u64{wptr}), {1, 1, 1}, temp_scratch(), {spans = {wspan}})
		return words, m
	}

	// 1. cf_index.comp: unsigned 32-bit folded array indices and const variables.
	{
		src := `#version 310 es
layout(local_size_x = 1) in;
push B { uint* w; } b;
const uint K = (0u - 1u) % 4u;
void main() {
    uint arr[4] = uint[4](10u, 11u, 12u, 13u);
    b.w[0] = arr[(~10u) % 4u];
    b.w[1] = arr[K];
}`
		w, m := run_words(t, src, 4)
		defer destroy(m)
		if w != nil {
			testing.expect_value(t, w[0], u32(11))
			testing.expect_value(t, w[1], u32(13))
		}
	}

	// 2. cf_switch.comp: uint switch labels folded in 32-bit unsigned (matches glslang on RADV: 10, 20, 30, 40, 99).
	{
		src := `#version 310 es
layout(local_size_x = 1) in;
push B { uint* w; } b;
uint pick(uint x) {
    switch (x) {
    case (~10u) % 4u: return 10u;
    case (0u - 1u) / 2u: return 20u;
    case (~0u) >> 4: return 30u;
    case (2147483648u + 2147483648u) + 5u: return 40u;
    default: return 99u;
    }
}
void main() {
    b.w[0] = pick(1u);
    b.w[1] = pick(0x7fffffffu);
    b.w[2] = pick(0x0fffffffu);
    b.w[3] = pick(5u);
    b.w[4] = pick(0xfffffffdu);
}`
		w, m := run_words(t, src, 8)
		defer destroy(m)
		if w != nil {
			testing.expect_value(t, w[0], u32(10))
			testing.expect_value(t, w[1], u32(20))
			testing.expect_value(t, w[2], u32(30))
			testing.expect_value(t, w[3], u32(40))
			testing.expect_value(t, w[4], u32(99))
			testing.expect(t, strings.contains(m.msl, "case 1u:"))
			testing.expect(t, strings.contains(m.msl, "case 2147483647u:"))
			testing.expect(t, strings.contains(m.msl, "case 268435455u:"))
			testing.expect(t, strings.contains(m.msl, "case 5u:"))
		}
	}

	// 3. cf_dup.comp and duplicate case labels after 32-bit int/uint folding.
	for tc in ([][2]string {
		{
			"layout(local_size_x = 1) in;\npush B { int* w; } b;\nvoid main() {\n    switch (b.w[0]) {\n    case -2147483647 - 1: b.w[1] = 1; break;\n    case 2147483647 + 1: b.w[1] = 2; break;\n    }\n}",
			"case -2147483648 is already handled",
		},
		{
			"layout(local_size_x = 1) in;\nvoid main() {\n    switch (0) {\n    case 2147483648: break;\n    case 2147483647 + 1: break;\n    }\n}",
			"case -2147483648 is already handled",
		},
		{
			"layout(local_size_x = 1) in;\nvoid main() {\n    switch (0u) {\n    case (2147483648u + 2147483648u) + 5u: break;\n    case 5u: break;\n    }\n}",
			"case 5 is already handled",
		},
		{
			"layout(local_size_x = 1) in;\nvoid main() {\n    switch (0) {\n    case -1: break;\n    case 0xffffffff: break;\n    }\n}",
			"case -1 is already handled",
		},
		{
			"layout(local_size_x = 1) in;\nvoid main() {\n    switch (0u) {\n    case 0u - 1u: break;\n    case ~0u: break;\n    }\n}",
			"case 4294967295 is already handled",
		},
	}) {
		m, errs, ok := compile(fmt.tprintf("#version 310 es\n%s", tc[0]), {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		msg := format_errors(errs, context.temp_allocator)
		testing.expectf(t, !ok && len(errs) == 1 && errs[0].code == .Case_Duplicate && strings.contains(msg, tc[1]), "expected %q, got:\n%s", tc[1], msg)
	}

	// 3b. GLSL ES 3.10 §6.2: case label type must match switch selector type (no int/uint mixing).
	for tc in ([][2]string {
		{
			"layout(local_size_x = 1) in;\npush B { uint* w; } b;\nvoid main() { switch (b.w[0]) { case -2: b.w[1] = 1u; break; default: break; } }",
			"case label must be uint, not int",
		},
		{
			"layout(local_size_x = 1) in;\npush B { uint* w; } b;\nvoid main() { switch (int(b.w[0])) { case 0xffffffffu: b.w[1] = 1u; break; default: break; } }",
			"case label must be int, not uint",
		},
		{
			"layout(local_size_x = 1) in;\nconst uint K = 1u;\nvoid main() { switch (0) { case K: break; } }",
			"case label must be int, not uint",
		},
		{
			"layout(local_size_x = 1) in;\nconst int K = 1;\nvoid main() { switch (0u) { case K: break; } }",
			"case label must be uint, not int",
		},
	}) {
		m, errs, ok := compile(fmt.tprintf("#version 310 es\n%s", tc[0]), {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		msg := format_errors(errs, context.temp_allocator)
		testing.expectf(t, !ok && len(errs) == 1 && errs[0].code == .Case_Type && strings.contains(msg, tc[1]), "expected %q, got:\n%s", tc[1], msg)
	}
	{
		m, errs, ok := compile("#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { switch (1.0) { case 1: break; } }", {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		testing.expect(t, !ok && len(errs) == 1 && errs[0].code == .Switch_Type)
	}

	// 4. 32-bit wrap-around and signedness across ~, -, +, *, /, %, >>, <<, comparisons, bools and ?:.
	{
		src := `#version 310 es
layout(local_size_x = 1) in;
push B { uint* w; } b;
const bool U_CMP = (~0u > 1u) && !(1u > ~0u) && (1u < ~0u) && !(~0u < 1u) && (~0u >= 1u) && !(1u >= ~0u) && (1u <= ~0u) && !(~0u <= 1u);
const bool S_CMP = ((2147483647 + 1) < 0) && (-1 < 1) && !(1 < -1) && (1 > -1) && !(-1 > 1) && (-1 <= 1) && !(1 <= -1) && (1 >= -1) && !(-1 >= 1) && ((~0) == -1) && ((2147483648) == (-2147483647 - 1));
const bool T_BOOL_NORM = bool(5u);
uint fold_u(uint x) {
    switch (x) {
    case ~10u: return 1u;                              // 0xfffffff5u (~)
    case -10u: return 2u;                              // 0xfffffff6u (unary -)
    case 0u - 3u: return 3u;                           // 0xfffffffdu (binary -)
    case 0x80000001u * 2u: return 4u;                  // 2u (*)
    case 0xfffffffeu / 3u: return 5u;                  // 0x55555554u (/)
    case 0xfffffffeu % 5u: return 6u;                  // 4u (%)
    case 0x80000000u >> 28: return 7u;                 // 8u (>> logical)
    case 0xf0000001u << 4: return 8u;                  // 16u (<< wrap)
    case U_CMP ? 100u : 200u: return 9u;               // unsigned comparisons (<, <=, >, >=)
    default: return 0u;
    }
}
int fold_i(int x) {
    switch (x) {
    case ~10: return 11;                               // -11 (~)
    case -(-2147483647 - 1): return 12;                // -2147483648 (unary - wrap)
    case (-2147483647 - 1) - 1: return 13;             // 2147483647 (binary - wrap)
    case 0x40000001 * 4: return 14;                    // 4 (* wrap)
    case (-2147483647 - 1) / -1 + 1: return 15;        // -2147483647 (INT_MIN / -1 wrap)
    case (-2147483647 - 1) % -1: return 16;            // 0 (INT_MIN % -1)
    case (-32) >> 3: return 17;                        // -4 (>> arithmetic)
    case 0x40000003 << 2: return 18;                   // 12 (<< wrap)
    case S_CMP ? 100 : 200: return 19;                 // signed comparisons (<, <=, >, >=)
    default: return 0;
    }
}
void main() {
    b.w[0] = fold_u(0xfffffff5u);
    b.w[1] = fold_u(0xfffffff6u);
    b.w[2] = fold_u(0xfffffffdu);
    b.w[3] = fold_u(2u);
    b.w[4] = fold_u(0x55555554u);
    b.w[5] = fold_u(4u);
    b.w[6] = fold_u(8u);
    b.w[7] = fold_u(16u);
    b.w[8] = fold_u(100u);
    b.w[9] = uint(fold_i(-11));
    b.w[10] = uint(fold_i(2147483648));
    b.w[11] = uint(fold_i(2147483647));
    b.w[12] = uint(fold_i(4));
    b.w[13] = uint(fold_i(-2147483647));
    b.w[14] = uint(fold_i(0));
    b.w[15] = uint(fold_i(-4));
    b.w[16] = uint(fold_i(12));
    b.w[17] = uint(fold_i(100));
    uint a_bool[int(bool(2)) + 1] = uint[2](7u, 9u);
    uint b_bool[uint(T_BOOL_NORM) + 1u] = uint[2](3u, 4u);
    b.w[18] = a_bool[1] * 10u + b_bool[1];
    uint a_mindiv[(((-2147483647 - 1) / -1) == 2147483648 && ((-2147483647 - 1) % -1) == 0 && (7 % -1) == 0) ? 2 : 1] = uint[2](5u, 6u);
    b.w[19] = a_mindiv[1];
}`
		w, m := run_words(t, src, 24)
		defer destroy(m)
		if w != nil {
			want := [?]u32{1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 94, 6}
			for v, i in want {
				testing.expect_value(t, w[i], v)
			}
			testing.expect(t, strings.contains(m.msl, "case (-2147483647 - 1):"))
		}
	}

	// 4b. Array sizes above max(i32) report Array_Size_Positive.
	for big_arr in ([]string {
		"layout(local_size_x = 1) in;\nvoid main() { uint a[0x80000000u]; }",
		"layout(local_size_x = 1) in;\nvoid main() { uint a[0xffffffffu]; }",
	}) {
		m, errs, ok := compile(fmt.tprintf("#version 310 es\n%s", big_arr), {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		testing.expectf(t, !ok && len(errs) == 1 && errs[0].code == .Array_Size_Positive, "expected Array_Size_Positive on %q, got %v", big_arr, errs)
	}

	// 5. Undefined shifts (< 0 or >= 32) do not fold as constant expressions.
	for bad_sh in ([]string {
		"layout(local_size_x = 1) in;\nvoid main() { switch (0) { case 1 << 32: break; } }",
		"layout(local_size_x = 1) in;\nvoid main() { switch (0u) { case 1u >> 32u: break; } }",
		"layout(local_size_x = 1) in;\nvoid main() { switch (0) { case 1 << -1: break; } }",
		"layout(local_size_x = 1) in;\nvoid main() { switch (0) { case 1 >> -1: break; } }",
	}) {
		m, errs, ok := compile(fmt.tprintf("#version 310 es\n%s", bad_sh), {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		testing.expectf(t, !ok && len(errs) > 0 && errs[0].code == .Case_Constant, "expected Case_Constant on %q, got %v", bad_sh, errs)
	}

	// 6. Integer literal validation across parse_primary, location, local_size, #if and #line,
	// plus GLSL ES 3.10 §4.1.3 handling of `2147483648` without `u` (signed -2147483648).
	for bad_lit in ([]string {
		// parse_primary
		"#version 310 es\nlayout(local_size_x = 1) in;\npush B { uint* w; } b;\nvoid main() { b.w[0] = 4294967304u; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { int x = 4294967296; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { uint x = 0x100000000u; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { int x = 040000000000; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { int x = 08; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { uint x = 09u; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { int x = 0x; }",
		"#version 310 es\nlayout(local_size_x = 1) in;\nvoid main() { uint x = 0xu; }",
		// layout(location = ...)
		"#version 310 es\nprecision highp float;\nlayout(location = 4294967296) out vec4 c;\nvoid main() { c = vec4(1.0); }",
		"#version 310 es\nprecision highp float;\nlayout(location = 4294967296u) out vec4 c;\nvoid main() { c = vec4(1.0); }",
		"#version 310 es\nprecision highp float;\nlayout(location = 08) out vec4 c;\nvoid main() { c = vec4(1.0); }",
		"#version 310 es\nprecision highp float;\nlayout(location = 0x) out vec4 c;\nvoid main() { c = vec4(1.0); }",
		// #if / #elif
		"#version 310 es\n#if 4294967296\n#endif\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#if 08\n#endif\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#if 0x\n#endif\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#if 0\n#elif 08\n#endif\nlayout(local_size_x = 1) in;\nvoid main() {}",
		// #line
		"#version 310 es\n#line 4294967296\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#line 4294967296u\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#line 08\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#line 0x\nlayout(local_size_x = 1) in;\nvoid main() {}",
		"#version 310 es\n#line 10 08\nlayout(local_size_x = 1) in;\nvoid main() {}",
	}) {
		stage := Stage.Fragment if strings.contains(bad_lit, "out vec4") else Stage.Compute
		m, errs, ok := compile(bad_lit, {profile = .Glsl, stage = stage})
		defer destroy(m)
		testing.expectf(t, !ok && len(errs) > 0 && errs[0].code == .Invalid_Int_Literal, "expected Invalid_Int_Literal on %q, got %v", bad_lit, errs)
	}

	// `2147483648` without `u` is signed -2147483648 (§4.1.3), while `2147483648u` is +2147483648.
	{
		m1, e1, ok1 := compile("#version 310 es\nlayout(local_size_x = 2147483648) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
		defer destroy(m1)
		testing.expect(t, !ok1 && len(e1) == 1 && e1[0].code == .Local_Size_Positive && e1[0].n == -2147483648)

		m2, e2, ok2 := compile("#version 310 es\nlayout(local_size_x = 2147483648u) in;\nvoid main() {}", {profile = .Glsl, stage = .Compute})
		defer destroy(m2)
		testing.expect(t, !ok2 && len(e2) == 1 && e2[0].code == .Local_Size_Max && e2[0].n == 2147483648)

		m3, e3, ok3 := compile("#version 310 es\nprecision highp float;\nlayout(location = 0xffffffff) out vec4 c;\nvoid main() { c = vec4(1.0); }", {profile = .Glsl, stage = .Fragment})
		defer destroy(m3)
		testing.expect(t, !ok3 && len(e3) == 1 && e3[0].code == .Location_Range && e3[0].n == -1)

		m4, e4, ok4 := compile("#version 310 es\nprecision highp float;\nlayout(location = 2147483648) out vec4 c;\nvoid main() { c = vec4(1.0); }", {profile = .Glsl, stage = .Fragment})
		defer destroy(m4)
		testing.expect(t, !ok4 && len(e4) == 1 && e4[0].code == .Location_Range && e4[0].n == -2147483648)

		m5, e5, ok5 := compile("#version 310 es\nprecision highp float;\nlayout(location = 2147483648u) out vec4 c;\nvoid main() { c = vec4(1.0); }", {profile = .Glsl, stage = .Fragment})
		defer destroy(m5)
		testing.expect(t, !ok5 && len(e5) == 1 && e5[0].code == .Location_Range && e5[0].n == 2147483648)

		// #if treats `2147483648` and `0xffffffff` as signed 32-bit (-2147483648 and -1).
		pp_src := `#version 310 es
#if 2147483648 < 0 && 0xffffffff == -1 && 037777777777 == -1 && 00 == 0
layout(local_size_x = 1) in;
push B { int* w; } b;
void main() {
    int k = 5;
    b.w[0] = (2147483648 < 0 && 4294967295 == -1) ? max(k, 2147483648) : -99;
}
#else
#error wrong_sign
#endif`
		w, m := run_words(t, pp_src, 4)
		defer destroy(m)
		if w != nil {
			testing.expect_value(t, i32(w[0]), i32(5))
			testing.expect(t, strings.contains(m.msl, "max(ok_k, (-2147483647 - 1))"))
		}
	}

	// 7. testdata/const_fold.comp compiles cleanly and passes spirv-val.
	{
		cf_bytes, rerr := os.read_entire_file("testdata/const_fold.comp", context.temp_allocator)
		testing.expect(t, rerr == nil)
		if rerr == nil {
			cm, cerrs, cok := compile(string(cf_bytes), {profile = .Glsl, stage = .Compute})
			defer destroy(cm)
			testing.expectf(t, cok, "const_fold.comp failed:\n%s", format_errors(cerrs, context.temp_allocator))
			if cok && have_spirv_val() {
				expect_valid_spirv(t, "const_fold.comp", cm.spirv)
			}
		}
	}
}

@(private = "file")
run_f32_interp :: proc(p: ^Program, push: []u8, width, height: int, out: [][4]f32, scratch: ^Scratch, opts: Run_Options) {
	saved_body, saved_init := p.jit_body, p.jit_init
	p.jit_body, p.jit_init = nil, nil
	defer {
		p.jit_body, p.jit_init = saved_body, saved_init
	}
	run_f32(p, push, width, height, out, scratch, opts)
}

@(private = "file")
run_f32_interp_fixed :: proc(m: ^Module, uniforms: []u8, width, height: int, out: [][4]f32, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_f32_interp(&m.program, push, width, height, out, temp_scratch(), ro)
}

@(test)
test_bound_channel_equivalence :: proc(t: ^testing.T) {
	TW, TH :: 7, 5
	r_tex: [TW * TH]f32
	rg_tex: [TW * TH][2]f32
	rgba_tex: [TW * TH][4]f32
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := y * TW + x
			r_tex[i] = f32((i * 5) % 19 - 7) * 0.25
			rg_tex[i] = {f32((i * 3 + 1) % 21 - 8) * 0.25, f32((i * 7 + 2) % 17 - 5) * 0.125}
			rgba_tex[i] = {
				f32((i * 3 + 2) % 23 - 9) * 0.25,
				f32((i * 5 + 4) % 19 - 6) * 0.125,
				f32((i * 7 + 1) % 25 - 10) * 0.25,
				f32((i * 2 + 3) % 13 - 3) * 0.25,
			}
		}
	}

	src := `#version 310 es
precision highp float;
uniform sampler2D s;
uniform sampler2D sFetch;
uniform int uLod;
layout(location = 0) out vec4 o;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 sz0 = textureSize(s, 0);
    ivec2 szDyn = textureSize(s, uLod);
    vec2 uv = (gl_FragCoord.xy / vec2(13.0, 9.0)) * 1.8 - 0.4;
    vec2 centre = (vec2(px.x % sz0.x, px.y % sz0.y) + 0.5) / vec2(sz0);
    vec4 a = texture(s, uv);
    vec4 b = texture(s, centre, 2.25);
    vec4 c = textureLod(s, uv, 3.75) + textureLod(s, centre, -1.5);
    vec4 d = textureGrad(s, uv * 0.9 + 0.05, vec2(0.25, 0.03), vec2(-0.02, 0.2));
    ivec2 fp = ivec2(px.x - 3, px.y - 2);
    vec4 f = texelFetch(sFetch, fp, 0);
    vec4 acc = a + b * 0.5 + c * 0.25 + d * 0.125 + f + vec4(vec2(sz0 + szDyn) * 0.01, 0.0, 0.0);
    if (((px.x + px.y) & 1) == 0) {
        vec4 q = textureLod(s, uv * 0.7, 0.0);
        acc += (dFdx(q) + dFdy(q)) * 0.25;
    }
    o = acc;
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	set_uniform(m, block, "uLod", {0})

	W, H :: 13, 9
	for comps in ([?]int{1, 2, 4}) {
		for filter in ([?]Channel_Filter{.Nearest, .Linear}) {
			cimg: Channel_Image
			switch comps {
			case 1:
				cimg = channel_image(r_tex[:], TW, TH, filter)
			case 2:
				cimg = channel_image(rg_tex[:], TW, TH, filter)
			case:
				cimg = channel_image(rgba_tex[:], TW, TH, filter)
			}

			out_bound_jit := make([][4]f32, W * H, context.temp_allocator)
			out_bound_vm := make([][4]f32, W * H, context.temp_allocator)
			cimgs := [2]Channel_Image{cimg, cimg}
			b_opts := Run_Options{x = 1, y = 1, w = 11, h = 7}

			run_f32_fixed(m, block, W, H, out_bound_jit, cimgs[:], b_opts)
			run_f32_interp_fixed(m, block, W, H, out_bound_vm, cimgs[:], b_opts)

			wj := slice.reinterpret([]u32, out_bound_jit)
			wv := slice.reinterpret([]u32, out_bound_vm)
			for i in 0 ..< len(wj) {
				if wj[i] != wv[i] {
					testing.expectf(t, false, "mismatch comps=%d filter=%v word=%d: bound_jit=%08x bound_vm=%08x", comps, filter, i, wj[i], wv[i])
					break
				}
			}
		}
	}

	// Non-zero lod on textureSize still returns the single-level bound image's size,
	// plus NaN / +-Inf / huge UVs, INT_MIN / INT_MAX texelFetch, and side-effecting coordinates.
	edge_src := `#version 310 es
precision highp float;
uniform sampler2D sNear;
uniform sampler2D sLin;
uniform float uZero;
layout(location = 0) out vec4 o;
void main() {
    float nanv = uZero / uZero;
    float pinf = 1.0 / uZero;
    float ninf = -1.0 / uZero;
    vec4 a = textureLod(sNear, vec2(nanv, pinf), 5.0) +
             textureLod(sNear, vec2(pinf, nanv), 5.0) +
             textureLod(sNear, vec2(ninf, 1e35), 0.0) +
             textureLod(sNear, vec2(1e35, ninf), 0.0) +
             textureLod(sNear, vec2(-1e35, -1e35), 0.0);
    vec4 b = textureLod(sLin, vec2(nanv, pinf), 5.0) +
             textureLod(sLin, vec2(pinf, nanv), 5.0) +
             textureLod(sLin, vec2(ninf, 1e35), 0.0) +
             textureLod(sLin, vec2(1e35, ninf), 0.0) +
             textureLod(sLin, vec2(-1e35, -1e35), 0.0);
    int k = 1;
    vec4 f0 = texelFetch(sLin, ivec2(k++, 2), 0);
    ivec2 ip = ivec2(2, 1);
    vec4 f1 = texelFetch(sNear, ip, uZero == 0.0 ? (ip = ivec2(99, 99)).x : 0);
    vec4 oob = texelFetch(sNear, ivec2(-2147483647 - 1, 0), 0) +
               texelFetch(sNear, ivec2(0, -2147483647 - 1), 0) +
               texelFetch(sNear, ivec2(2147483647, 0), 0) +
               texelFetch(sNear, ivec2(0, 2147483647), 0) +
               texelFetch(sNear, ivec2(-1, 1), 0) +
               texelFetch(sNear, ivec2(1, -1), 0) +
               texelFetch(sNear, ivec2(7, 1), 0) +
               texelFetch(sNear, ivec2(1, 5), 0);
    ivec2 sz3 = textureSize(sLin, 3);
    o = a + b + f0 + f1 + oob * 100.0 + vec4(float(k), float(ip.x), vec2(sz3));
}`
	em, eerrs, eok := compile(edge_src, {profile = .Glsl, stage = .Fragment})
	defer destroy(em)
	testing.expectf(t, eok, "edge compile failed:\n%s", format_errors(eerrs, context.temp_allocator))
	if eok {
		eblock := alloc_block(max(em.block_size, 16))
		set_uniform(em, eblock, "uZero", {0})
		eimgs := []Channel_Image{
			channel_image(rgba_tex[:], TW, TH, .Nearest),
			channel_image(rgba_tex[:], TW, TH, .Linear),
		}
		ej := make([][4]f32, 16, context.temp_allocator)
		ev := make([][4]f32, 16, context.temp_allocator)
		run_f32_fixed(em, eblock, 4, 4, ej, eimgs)
		run_f32_interp_fixed(em, eblock, 4, 4, ev, eimgs)
		testing.expect(t, slice.equal(slice.reinterpret([]u32, ej), slice.reinterpret([]u32, ev)))
		// Verify k incremented once (to 2), ip ended at 99 while f1 fetched
		// at level 99 (past the one level: 0), oob was 0, and sz3 == (7, 5).
		want_f0 := rgba_tex[2 * TW + 1]
		want_f1: [4]f32
		c_bl := rgba_tex[(TH - 1) * TW + 0]
		c_tr := rgba_tex[0 * TW + (TW - 1)]
		c_tl := rgba_tex[0]
		expected := (c_bl * 2 + c_tr * 2 + c_tl) * 2 + want_f0 + want_f1 + [4]f32{2, 99, TW, TH}
		for c in 0 ..< 4 {
			testing.expect_value(t, ej[0][c], expected[c])
		}
		// Unbound channels read zero and return textureSize (1, 1), while k++ still runs once.
		uj := make([][4]f32, 16, context.temp_allocator)
		uv_out := make([][4]f32, 16, context.temp_allocator)
		run_f32_fixed(em, eblock, 4, 4, uj)
		run_f32_interp_fixed(em, eblock, 4, 4, uv_out)
		testing.expect_value(t, uj[0], [4]f32{2, 99, 1, 1})
		testing.expect(t, slice.equal(slice.reinterpret([]u32, uj), slice.reinterpret([]u32, uv_out)))
	}

	// Shadertoy profile (flip_y = true) with bound Channel_Image: texture() flips uv.y and texelFetch() reads max_y - p.y.
	st_src := `void mainImage(out vec4 col, in vec2 fragCoord) {
    ivec2 p = ivec2(fragCoord);
    vec4 f_in = texelFetch(iChannel0, ivec2(1, 0), 0);
    vec4 f_oob = texelFetch(iChannel0, ivec2(1, -1), 0) + texelFetch(iChannel0, ivec2(1, 5), 0);
    vec4 t_bot = texture(iChannel0, vec2(1.5 / 7.0, 0.5 / 5.0));
    col = vec4(f_in.x, t_bot.x, f_oob.w, float(p.x >= 0 ? 1 : 0));
}`
	sm, serrs, sok := compile(st_src, {profile = .Shadertoy})
	defer destroy(sm)
	testing.expectf(t, sok, "shadertoy compile failed:\n%s", format_errors(serrs, context.temp_allocator))
	if sok {
		sblock := alloc_block(sm.block_size)
		write_builtins(sblock, {resolution = {4, 2, 1}})
		// Use compile_program Buffer A so alpha/HDR floats are unclamped.
		g, gerrs, gok := compile_program({
			sources = #partial {.Buffer_A = st_src, .Image = "void mainImage(out vec4 c, in vec2 fc) { c = texelFetch(iChannel0, ivec2(fc), 0); }"},
			channels = #partial {.Buffer_A = {0 = {.External, 0}}, .Image = {0 = {.Buffer, u8(Pass_Kind.Buffer_A)}}},
		})
		defer destroy_program(g)
		testing.expectf(t, gok, "graph compile failed:\n%s", format_errors(gerrs, context.temp_allocator))
		if gok {
			bm := g.passes[0].module
			bj := make([][4]f32, 8, context.temp_allocator)
			bv := make([][4]f32, 8, context.temp_allocator)
			st_imgs := [1]Channel_Image{channel_image(r_tex[:], TW, TH, .Nearest)}
			run_f32_fixed(bm, sblock, 4, 2, bj, st_imgs[:])
			run_f32_interp_fixed(bm, sblock, 4, 2, bv, st_imgs[:])
			testing.expect(t, slice.equal(slice.reinterpret([]u32, bj), slice.reinterpret([]u32, bv)))
			// Shadertoy y=0 flips to row TH-1 = 4, x=1.
			want_flip := r_tex[(TH - 1) * TW + 1]
			testing.expect_value(t, bj[0], [4]f32{want_flip, want_flip, 0, 1})
		}
	}
}

// ---- bound channels: the sampling rule (Channel_Filter) ------------------------------------
//
// An independent statement of the rule, as a sampler callback, for the
// bound images to match bit for bit in the JIT and the interpreter.

@(private = "file")
ref_level :: proc(im: ^Channel_Image, l: int) -> (bytes: []u8, w, h, pitch: int) {
	tb := channel_texel_bytes(im.format, im.components)
	if l == 0 {
		bytes = slice.to_bytes(im.data) if im.format == .F32 else im.pixels
		w, h, pitch = im.width, im.height, im.stride
	} else {
		lv := im.levels[l - 1]
		bytes, w, h, pitch = lv.texels, lv.width, lv.height, lv.stride
	}
	if pitch == 0 {
		pitch = w * tb
	}
	return
}

@(private = "file")
ref_comps :: proc(im: ^Channel_Image) -> int {
	switch im.format {
	case .F32:             return im.components
	case .Rgba8, .Rgba16f: return 4
	case .Gray8, .Gray16:  return 1
	}
	return 0
}

// Component k of texel (x, y) of level l as stored (bytes and u16 as integers).
@(private = "file")
ref_stored :: proc(im: ^Channel_Image, l, x, y, k: int) -> f64 {
	b, _, _, pitch := ref_level(im, l)
	row := b[y * pitch:]
	switch im.format {
	case .F32:     return f64((^f32)(&row[(x * im.components + k) * 4])^)
	case .Rgba8:   return f64(row[x * 4 + k])
	case .Gray8:   return f64(row[x])
	case .Gray16:  return f64(u16(row[x * 2]) | u16(row[x * 2 + 1]) << 8)
	case .Rgba16f: return f64(f16_to_f32(u16(row[x * 8 + k * 2]) | u16(row[x * 8 + k * 2 + 1]) << 8))
	}
	return 0
}

@(private = "file")
ref_unorm :: proc(f: Channel_Format) -> f64 {
	#partial switch f {
	case .Rgba8, .Gray8: return 255
	case .Gray16:        return 65535
	}
	return 1
}

// Rounds y in [0, 256] to nearest even; NaN to 0.
@(private = "file")
ref_rne :: proc(y: f64) -> int {
	if !(y >= 0 && y <= 256) {
		return 0
	}
	f := math.floor(y)
	r := int(f)
	if y - f > 0.5 || (y - f == 0.5 && r % 2 != 0) {
		r += 1
	}
	return r
}

@(private = "file")
ref_index :: proc(g: f64, n: int, wrap: Channel_Wrap) -> (i0, i1: int) {
	i := -2147483648 if g != g || g < -2147483648 else (2147483646 if g > 2147483646 else int(g))
	if wrap == .Repeat {
		i0 = ((i % n) + n) % n
		i1 = (i0 + 1) % n
	} else {
		i0, i1 = clamp(i, 0, n - 1), clamp(i + 1, 0, n - 1)
	}
	return
}

// One level's tap: the stored values blended (Channel_Filter).
@(private = "file")
ref_bound_tap :: proc(im: ^Channel_Image, l: int, u, v: f32) -> (res: [4]f32) {
	_, w, h, _ := ref_level(im, l)
	comps := ref_comps(im)
	if im.filter == .Nearest {
		x, _ := ref_index(math.floor(f64(u) * f64(w)), w, im.wrap[0])
		y, _ := ref_index(math.floor(f64(v) * f64(h)), h, im.wrap[1])
		for k in 0 ..< comps {
			res[k] = f32(ref_stored(im, l, x, y, k))
		}
		return
	}
	ex, ey := f64(u) * f64(w) - 0.5, f64(v) * f64(h) - 0.5
	gx, gy := math.floor(ex), math.floor(ey)
	tx, ty := f32(ref_rne((ex - gx) * 256)) / 256, f32(ref_rne((ey - gy) * 256)) / 256
	x0, x1 := ref_index(gx, w, im.wrap[0])
	y0, y1 := ref_index(gy, h, im.wrap[1])
	for k in 0 ..< comps {
		c00, c10 := f32(ref_stored(im, l, x0, y0, k)), f32(ref_stored(im, l, x1, y0, k))
		c01, c11 := f32(ref_stored(im, l, x0, y1, k)), f32(ref_stored(im, l, x1, y1, k))
		top := c00 + (c10 - c00) * tx
		bot := c01 + (c11 - c01) * tx
		res[k] = top + (bot - top) * ty
	}
	return
}

@(private = "file")
ref_bound_sample :: proc(im: ^Channel_Image, u, v, lod: f32) -> [4]f32 {
	n := 1 + len(im.levels)
	l0, w := 0, 0
	if n > 1 && lod > 0 {
		lc := min(lod, f32(n - 1))
		l0 = int(lc)
		if l0 < n - 1 {
			w = ref_rne(f64(lc - f32(l0)) * 256)
		}
	}
	s := ref_bound_tap(im, l0, u, v)
	if w > 0 {
		s1 := ref_bound_tap(im, l0 + 1, u, v)
		for k in 0 ..< 4 {
			s[k] = s[k] + (s1[k] - s[k]) * (f32(w) / 256)
		}
	}
	comps := ref_comps(im)
	res := [4]f32{0, 0, 0, 1}
	for k in 0 ..< comps {
		res[k] = s[k] / f32(ref_unorm(im.format)) if ref_unorm(im.format) != 1 else s[k]
	}
	return res
}

@(private = "file")
canon_v4 :: proc(v: [4]f32) -> [4]f32 {
	out := v
	for &x in out {
		if x != x {
			x = transmute(f32)u32(0x7fc0_0000)
		}
	}
	return out
}

@(private = "file")
run_targets_interp :: proc(p: ^Program, push: []u8, width, height: int, targets: [][][4]f32, scratch: ^Scratch, opts: Run_Options) {
	saved_body, saved_init := p.jit_body, p.jit_init
	p.jit_body, p.jit_init = nil, nil
	defer {
		p.jit_body, p.jit_init = saved_body, saved_init
	}
	run_targets(p, push, width, height, targets, scratch, opts)
}

@(private = "file")
run_fragment_interp_fixed :: proc(m: ^Module, uniforms: []u8, quads: Fragment_Quads, targets: [][][4]f32, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	saved_body, saved_init := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	defer {
		m.program.jit_body, m.program.jit_init = saved_body, saved_init
	}
	shaded := make([]Quad_Lanes, quads.count, context.temp_allocator)
	run_fragment(&m.program, push, quads, targets, shaded, temp_scratch(), ro)
}

@(private = "file")
run_targets_interp_fixed :: proc(m: ^Module, uniforms: []u8, width, height: int, targets: [][][4]f32, textures: []Channel_Image = nil, opts: Run_Options = {}) {
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, uniforms, textures, opts)
	run_targets_interp(&m.program, push, width, height, targets, temp_scratch(), ro)
}

// A test image: `format` texels from a seeded LCG, with every level of
// the chain when `mips` (for F32 `comps` components), in `arena`. Rgba16f
// and F32 include an infinity and a NaN, Rgba16f subnormals.
@(private = "file")
make_test_image :: proc(format: Channel_Format, comps, w, h: int, mips: bool, seed: u32) -> Channel_Image {
	tb := channel_texel_bytes(format, comps)
	state := seed * 2654435761 + 1
	next :: proc(s: ^u32) -> u32 {
		s^ = s^ * 1664525 + 1013904223
		return s^ >> 8
	}
	fill :: proc(b: []u8, format: Channel_Format, s: ^u32) {
		switch format {
		case .Rgba8, .Gray8:
			for &x in b {
				x = u8(next(s))
			}
		case .Gray16:
			for i := 0; i < len(b); i += 2 {
				v := u16(next(s))
				b[i], b[i + 1] = u8(v), u8(v >> 8)
			}
		case .Rgba16f:
			for i := 0; i < len(b); i += 2 {
				r := next(s)
				hv := u16(0x3c00 + (r & 0x07ff) - 0x0400) | u16(r >> 12 & 1) << 15 // around 1
				switch r % 61 {
				case 0: hv = 0x7c00            // inf
				case 1: hv = 0x7e01 | 0x8000   // NaN
				case 2: hv = u16(r >> 13 & 0x3ff) // subnormal
				case 3: hv = 0x7bff            // the largest
				}
				b[i], b[i + 1] = u8(hv), u8(hv >> 8)
			}
		case .F32:
			for i := 0; i < len(b); i += 4 {
				r := next(s)
				f := f32(i32(r & 0xffff) - 0x8000) / 4096
				switch r % 97 {
				case 0: f = math.inf_f32(1)
				case 1: f = math.nan_f32()
				}
				(^f32)(&b[i])^ = f
			}
		}
	}
	// Level 0's rows 3 texels apart from the next row's start past their end
	// (stride) with every other seed.
	stride := (w + 3) * tb if seed % 2 == 1 else 0
	rows := stride * (h - 1) + w * tb if stride != 0 else w * h * tb
	im := Channel_Image{width = w, height = h, filter = .Nearest, format = format, stride = stride}
	if format == .F32 {
		im.components = comps
		im.data = make([]f32, rows / 4, context.temp_allocator)
		fill(slice.to_bytes(im.data), format, &state)
	} else {
		im.pixels = make([]u8, rows, context.temp_allocator)
		fill(im.pixels, format, &state)
	}
	if mips {
		lv := make([dynamic]Channel_Level, 0, 16, context.temp_allocator)
		lw, lh := w, h
		for lw > 1 || lh > 1 {
			lw, lh = max(lw >> 1, 1), max(lh >> 1, 1)
			b := make([]u8, lw * lh * tb + 8, context.temp_allocator)[:lw * lh * tb]
			fill(b, format, &state)
			append(&lv, Channel_Level{texels = b, width = lw, height = lh})
		}
		im.levels = lv[:]
	}
	return im
}

@(private = "file")
BOUND_RULE_SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
uniform sampler2D sFetch;
uniform vec4 uXform;
uniform vec4 uLod;
uniform float uZero;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
void main() {
    vec2 fc = gl_FragCoord.xy;
    ivec2 p = ivec2(fc);
    vec2 uv = fc * uXform.xy + uXform.zw;
    if (p.x == 0) uv.x = uZero / uZero;
    if (p.x == 1) uv.y = 1.0 / uZero;
    if (p.x == 2) uv.x = -1.0 / uZero;
    if (p.x == 3 && p.y < 4) uv = vec2(1e30, -3e9);
    float lod = fc.x * uLod.x + fc.y * 0.37 + uLod.y;
    if (p.y == 1) lod = uZero / uZero;
    if (p.y == 2) lod = 1.0 / uZero;
    if (p.y == 3) lod = -1.0 / uZero;
    if (p.y == 4) lod = floor(lod) + float(p.x % 4) / 512.0;
    o0 = texture(s, uv * (1.0 + fc.y * uLod.w), uLod.z);
    o1 = textureLod(s, uv, lod);
    o2 = textureGrad(s, uv, vec2(uLod.w * fc.x * 0.4, 0.003), vec2(0.002, uLod.w * fc.y * 0.5));
    o3 = texelFetch(sFetch, ivec2(p.x - 3, p.y - 2), (p.x + p.y) % 7 - 1);
}`

// Every format, filter, wrap and level rule: the bound image (JIT and
// interpreter) equals bit for bit a callback stating the rule
// (ref_bound_sample), at edges and ties, negative, huge, NaN and infinite
// coordinates and lods, texelFetch in and out of range and textureSize.
@(test)
test_bound_channel_rule :: proc(t: ^testing.T) {
	m, errs, ok := compile(BOUND_RULE_SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	W, H :: 24, 20
	Config :: struct {
		format: Channel_Format,
		comps:  int,
	}
	configs := [?]Config{{.F32, 1}, {.F32, 2}, {.F32, 4}, {.Rgba8, 4}, {.Gray8, 1}, {.Gray16, 1}, {.Rgba16f, 4}}
	TW, TH :: 13, 7
	xforms := [?][4]f32 {
		{1.6 / W, 1.6 / H, -0.3, -0.3},                    // magnified, past every edge
		{80.0 / W, 70.0 / H, -40, -33},                     // huge, repeating
		{1.0 / (512 * TW), 1.0 / (512 * TH), 0.5 / TW, 0},  // ties: fractions of 1/512
		{1.0 / (2 * TW), 1.0 / (4 * TH), 0, 0},             // texel centres and edges
		{9.0 / W, 7.0 / H, 0.01, -0.02},                    // minified
	}
	lods := [?][4]f32{{0.21, -1.3, 0, 0.11}, {0.05, 0.5, -0.75, 0.9}, {0.4, 2.0, 1.5, 0.02}}
	mismatches := 0
	n_cases := 0
	for cfg, ci in configs {
		for filter in Channel_Filter {
			for wrap in ([4][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Repeat}, {.Repeat, .Clamp}, {.Clamp, .Repeat}}) {
				// Levels: level 0 alone, the whole chain (4), and 2 and 3 of it.
				for n_levels in ([4]int{1, 0, 2, 3}) {
					mips := n_levels != 1
					im := make_test_image(cfg.format, cfg.comps, TW, TH, mips, u32(ci * 31 + int(filter) * 7 + int(mips)))
					if n_levels > 1 {
						im.levels = im.levels[:n_levels - 1]
					}
					im.filter, im.wrap = filter, wrap
					fetch_im := im
					imgs := [2]Channel_Image{im, fetch_im}
					for xf_, xi in xforms {
						xf := xf_
						lx := lods[(xi + int(mips)) % len(lods)]
						set_uniform(m, block, "uXform", xf[:])
						set_uniform(m, block, "uLod", lx[:])
						set_uniform(m, block, "uZero", {0})
						outs: [2][4][][4]f32
						for &o in outs {
							for &tg in o {
								tg = make([][4]f32, W * H, context.temp_allocator)
							}
						}
						run_targets_fixed(m, block, W, H, outs[0][:], imgs[:])
						run_targets_interp_fixed(m, block, W, H, outs[1][:], imgs[:])
						n_cases += 1
						canon_word :: proc(u: u32) -> u32 {
							return 0x7fc0_0000 if (u & 0x7fff_ffff) > 0x7f80_0000 else u
						}
						for target in 0 ..< 4 {
							wj := slice.reinterpret([]u32, outs[0][target])
							wv := slice.reinterpret([]u32, outs[1][target])
							for i in 0 ..< len(wj) {
								if wj[i] != wv[i] {
									if mismatches < 12 {
										testing.expectf(t, false, "%v/%d %v %v levels=%d xform %d target %d pixel (%d, %d) comp %d: jit %08x vm %08x",
											cfg.format, cfg.comps, filter, wrap, 1 + len(im.levels), xi, target, (i / 4) % W, i / 4 / W, i % 4, wj[i], wv[i])
									}
									mismatches += 1
									break
								}
								if target == 1 || target == 3 {
									pix := i / 4
									px, py := pix % W, pix / W
									ref_v: [4]f32
									if target == 1 {
										fc := [2]f32{f32(px) + 0.5, f32(py) + 0.5}
										uv := [2]f32{fc.x * xf.x + xf.z, fc.y * xf.y + xf.w}
										if px == 0 { uv.x = math.nan_f32() }
										if px == 1 { uv.y = math.inf_f32(1) }
										if px == 2 { uv.x = math.inf_f32(-1) }
										if px == 3 && py < 4 { uv = {1e30, -3e9} }
										lod := fc.x * lx.x + fc.y * 0.37 + lx.y
										if py == 1 { lod = math.nan_f32() }
										if py == 2 { lod = math.inf_f32(1) }
										if py == 3 { lod = math.inf_f32(-1) }
										if py == 4 { lod = math.floor(lod) + f32(px % 4) / 512.0 }
										ref_v = ref_bound_sample(&im, uv.x, uv.y, lod)
									} else {
										ref_v = ref_bound_fetch_texel(&fetch_im, px - 3, py - 2, (px + py) % 7 - 1)
									}
									rw := canon_word(transmute(u32)ref_v[i % 4])
									if wj[i] != rw {
										if mismatches < 12 {
											testing.expectf(t, false, "%v/%d %v %v levels=%d xform %d target %d pixel (%d, %d) comp %d: got %08x, rule %08x",
												cfg.format, cfg.comps, filter, wrap, 1 + len(im.levels), xi, target, px, py, i % 4, wj[i], rw)
										}
										mismatches += 1
										break
									}
								}
							}
						}
					}
				}
			}
		}
	}
	testing.expectf(t, mismatches == 0, "%d mismatching targets in %d cases", mismatches, n_cases)
}

// textureSize of a bound channel: level clamp(lod, 0, levels - 1)'s size,
// per lane, in both engines, int lods clamped signed and uint ones unsigned.
@(test)
test_bound_channel_texture_size :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
layout(location = 0) out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int lod = p.x + 8 * p.y - 3;
    if (p.y == 3) lod = -2147483647 - 1;
    if (p.y == 3 && p.x == 1) lod = 2147483647;
    o = vec4(vec2(textureSize(s, lod)), 0.0, 1.0);
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	for mips in ([2]bool{false, true}) {
		im := make_test_image(.Rgba8, 4, 37, 5, mips, 3)
		for jit in ([2]bool{true, false}) {
			out := make([][4]f32, 8 * 4, context.temp_allocator)
			if jit {
				run_f32_fixed(m, nil, 8, 4, out, {im})
			} else {
				run_f32_interp_fixed(m, nil, 8, 4, out, {im})
			}
			for y in 0 ..< 4 {
				for x in 0 ..< 8 {
					lod := x + 8 * y - 3
					if y == 3 {
						lod = -2147483648 if x != 1 else 2147483647
					}
					l := clamp(lod, 0, len(im.levels))
					w, h := 37, 5
					if l > 0 {
						w, h = im.levels[l - 1].width, im.levels[l - 1].height
					}
					testing.expectf(t, out[y * 8 + x] == {f32(w), f32(h), 0, 1}, "mips=%v jit=%v lod %d: got %v, want %d x %d", mips, jit, lod, out[y * 8 + x], w, h)
				}
			}
		}
	}

	// A uint lod clamps unsigned: 0x80000000u and up pick the top level,
	// as level 0's size >> lod does unbound.
	USRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
layout(location = 0) out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint lod = uint(p.x + 8 * p.y);
    if (p.y == 3) lod = 0x7ffffff8u + uint(p.x);
    if (p.y == 3 && p.x >= 4) lod = 0xfffffffcu + uint(p.x - 4);
    if (p.y == 3 && p.x == 0) lod = 0x80000000u;
    o = vec4(vec2(textureSize(s, lod)), 0.0, 1.0);
}`
	um, uerrs, uok := compile(USRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(um)
	if !testing.expectf(t, uok, "compile failed:\n%s", format_errors(uerrs, context.temp_allocator)) {
		return
	}
	for format in ([2]Channel_Format{.Gray8, .Rgba8}) {
		for mips in ([2]bool{false, true}) {
			im := make_test_image(format, 4 if format == .Rgba8 else 1, 37, 5, mips, 5)
			for jit in ([2]bool{true, false}) {
				out := make([][4]f32, 8 * 4, context.temp_allocator)
				if jit {
					run_f32_fixed(um, nil, 8, 4, out, {im})
				} else {
					run_f32_interp_fixed(um, nil, 8, 4, out, {im})
				}
				for y in 0 ..< 4 {
					for x in 0 ..< 8 {
						lod := u32(x + 8 * y)
						if y == 3 {
							lod = 0x7ffffff8 + u32(x) if x < 4 else 0xfffffffc + u32(x - 4)
							if x == 0 {
								lod = 0x80000000
							}
						}
						l := int(min(lod, u32(len(im.levels))))
						w, h := 37, 5
						if l > 0 {
							w, h = im.levels[l - 1].width, im.levels[l - 1].height
						}
						testing.expectf(t, out[y * 8 + x] == {f32(w), f32(h), 0, 1}, "%v mips=%v jit=%v uint lod %x: got %v, want %d x %d", format, mips, jit, lod, out[y * 8 + x], w, h)
					}
				}
			}
		}
	}
}

// Every stored value of every byte format decodes as the rule says
// (u8 / 255, u16 / 65535, every half as f16_to_f32, a NaN leaving the
// target canonical), through texelFetch and Nearest in both engines, with rows `stride` bytes
// apart and Gray texels at every byte alignment.
@(test)
test_bound_channel_decode :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
uniform sampler2D sNear;
uniform vec2 uSize;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    o0 = texelFetch(s, p, 0);
    o1 = textureLod(sNear, gl_FragCoord.xy / uSize, 0.0);
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	W :: 256
	Case :: struct {
		format: Channel_Format,
		h:      int,
		offset: int, // the texels' byte offset in their buffer
		pad:    int, // bytes past each row
	}
	cases := [?]Case{
		{.Rgba8, 1, 0, 4}, {.Gray8, 1, 0, 0}, {.Gray8, 1, 1, 3}, {.Gray8, 1, 2, 1}, {.Gray8, 1, 3, 0},
		{.Gray16, 256, 0, 2}, {.Gray16, 256, 2, 0}, {.Rgba16f, 256, 0, 8}, {.Rgba16f, 256, 4, 0},
	}
	for c in cases {
		tb := channel_texel_bytes(c.format, 0)
		stride := W * tb + c.pad
		buf := make([]u8, c.offset + stride * c.h, context.temp_allocator)
		px := buf[c.offset:]
		want := make([][4]f32, W * c.h, context.temp_allocator)
		for y in 0 ..< c.h {
			for x in 0 ..< W {
				i := y * W + x
				row := px[y * stride:]
				switch c.format {
				case .Rgba8:
					for k in 0 ..< 4 {
						b := u8((x + 85 * k) & 255)
						row[x * 4 + k] = b
						want[i][k] = f32(b) / 255
					}
				case .Gray8:
					row[x] = u8(x)
					want[i] = {f32(x) / 255, 0, 0, 1}
				case .Gray16:
					v := u16(i)
					row[x * 2], row[x * 2 + 1] = u8(v), u8(v >> 8)
					want[i] = {f32(v) / 65535, 0, 0, 1}
				case .Rgba16f:
					for k in 0 ..< 4 {
						v := u16((i + 16384 * k) & 0xffff)
						row[x * 8 + k * 2], row[x * 8 + k * 2 + 1] = u8(v), u8(v >> 8)
						want[i][k] = f16_to_f32(v)
					}
				case .F32:
				}
			}
		}
		im := Channel_Image{format = c.format, pixels = px[:stride * (c.h - 1) + W * tb], width = W, height = c.h, stride = stride}
		size := [2]f32{W, f32(c.h)}
		set_uniform(m, block, "uSize", size[:])
		for jit in ([2]bool{true, false}) {
			outs: [2][][4]f32
			outs[0] = make([][4]f32, W * c.h, context.temp_allocator)
			outs[1] = make([][4]f32, W * c.h, context.temp_allocator)
			imgs := [2]Channel_Image{im, im}
			if jit {
				run_targets_fixed(m, block, W, c.h, outs[:], imgs[:])
			} else {
				run_targets_interp_fixed(m, block, W, c.h, outs[:], imgs[:])
			}
			bad := 0
			for o in outs {
				g := slice.reinterpret([]u32, o)
				w := slice.reinterpret([]u32, want)
				for i in 0 ..< len(w) {
					// A NaN leaves a target as 0x7fc00000 (`canonical`).
					want_i := w[i] if want[i / 4][i % 4] == want[i / 4][i % 4] else 0x7fc0_0000
					if g[i] != want_i {
						if bad < 4 {
							testing.expectf(t, false, "%v offset %d jit=%v texel %d comp %d: got %08x, want %08x", c.format, c.offset, jit, i / 4, i % 4, g[i], want_i)
						}
						bad += 1
					}
				}
			}
		}
	}
}

// texture() with levels: the bias plus the level the quad's derivatives
// pick, as the sampler callback gets it, through emit_chan_quad_levels /
// a_emit_quad_levels with live values around it; and a bound channel in compute.
@(test)
test_bound_channel_implicit_lod :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
uniform float uScale, uBias;
layout(location = 0) out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy * gl_FragCoord.yx * uScale;
    float a = uv.x * 3.0, b = uv.y * 5.0, c = a * b, d = a - b, e = c + d, f = c * d;
    vec4 t0 = texture(s, uv);
    vec4 t1 = texture(s, uv * 1.7, uBias);
    o = t0 + t1 * 0.5 + vec4(a, b, c, d) * 1e-3 + vec4(e, f, 0.0, 0.0) * 1e-4;
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	W, H :: 40, 24
	for format in ([3]Channel_Format{.Rgba8, .Rgba16f, .F32}) {
		im := make_test_image(format, 4, 64, 32, true, 11)
		im.filter, im.wrap = .Linear, {.Repeat, .Clamp}
		// The last scale's squared derivatives are subnormal (quad_level8's
		// 2^24 rescale), its bias bringing their levels into the chain.
		for scale, si in ([4]f32{0.0007, 0.004, 0.02, 1e-23}) {
			set_uniform(m, block, "uScale", {scale})
			set_uniform(m, block, "uBias", {70 if si == 3 else -0.4})
			outs: [2][][4]f32
			for &o in outs {
				o = make([][4]f32, W * H, context.temp_allocator)
			}
			run_f32_fixed(m, block, W, H, outs[0], {im})
			run_f32_interp_fixed(m, block, W, H, outs[1], {im})
			a, b := slice.reinterpret([]u32, outs[0]), slice.reinterpret([]u32, outs[1])
			for i in 0 ..< len(a) {
				if a[i] != b[i] {
					testing.expectf(t, false, "%v scale %v word %d: jit %08x vm %08x", format, scale, i, a[i], b[i])
					break
				}
			}
		}
	}

	// quad_level8 edge cases: NaN in x2 with larger finite y2, m == 0 with +100
	// bias, m == +inf with -100 bias, and x2 = y2 = NaN.
	{
		EDGE_SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
uniform sampler2D pts;
layout(location = 0) out vec4 o;
void main() {
    vec4 p = texelFetch(pts, ivec2(gl_FragCoord.xy), 0);
    o = texture(s, p.xy, p.z);
}`
		em, eerrs, eok := compile(EDGE_SRC, {profile = .Glsl, stage = .Fragment})
		defer destroy(em)
		if !testing.expectf(t, eok, "edge compile failed:\n%s", format_errors(eerrs, context.temp_allocator)) {
			return
		}
		im := make_test_image(.Rgba8, 4, 64, 32, true, 13)
		im.filter, im.wrap = .Linear, {.Clamp, .Clamp}
		nan := math.nan_f32()
		pts_data := [16][4]f32{}
		set_quad :: proc(d: ^[16][4]f32, q: int, c00, c10, c01, c11: [2]f32, bias: f32) {
			x := q * 2
			d[x] = {c00.x, c00.y, bias, 0}
			d[x + 1] = {c10.x, c10.y, bias, 0}
			d[8 + x] = {c01.x, c01.y, bias, 0}
			d[8 + x + 1] = {c11.x, c11.y, bias, 0}
		}
		set_quad(&pts_data, 0, {0.25, 0.25}, {nan, 0.25}, {0.25, 4.25}, {0.25, 4.25}, 0)
		set_quad(&pts_data, 1, {0.25, 0.25}, {0.25, 0.25}, {0.25, 0.25}, {0.25, 0.25}, 100)
		set_quad(&pts_data, 2, {0.25, 0.25}, {1e38, 0.25}, {0.25, 0.25}, {0.25, 0.25}, -100)
		set_quad(&pts_data, 3, {nan, nan}, {0.25, 0.25}, {0.25, 0.25}, {0.25, 0.25}, 0)
		pts := Channel_Image{data = slice.reinterpret([]f32, pts_data[:]), width = 8, height = 2, format = .F32, components = 4, filter = .Nearest, wrap = {.Clamp, .Clamp}}
		outs: [2][][4]f32
		for &o in outs {
			o = make([][4]f32, 16, context.temp_allocator)
		}
		imgs := [2]Channel_Image{im, pts}
		run_f32_fixed(em, nil, 8, 2, outs[0], imgs[:])
		run_f32_interp_fixed(em, nil, 8, 2, outs[1], imgs[:])
		a, b := slice.reinterpret([]u32, outs[0]), slice.reinterpret([]u32, outs[1])
		for i in 0 ..< len(a) {
			if a[i] != b[i] {
				testing.expectf(t, false, "quad_level8 edge word %d: jit %08x vm %08x", i, a[i], b[i])
				break
			}
		}
	}

	CS :: `#version 310 es
layout(local_size_x = 8, local_size_y = 2) in;
push P {
    vec4* v;
    texture2D s;
    sampler smp;
} p;
void main() {
    uvec2 g = gl_GlobalInvocationID.xy;
    vec2 uv = vec2(g) * vec2(0.173, 0.291) - 0.4;
    p.v[g.y * 16u + g.x] = textureLod(p.s, p.smp, uv, float(g.x) * 0.37) + texelFetch(p.s, ivec2(g) - 1, int(g.y) % 3);
}`
	cm, cerrs, cok := compile(CS, {profile = .Glsl, stage = .Compute})
	defer destroy(cm)
	if !testing.expectf(t, cok, "compute compile failed:\n%s", format_errors(cerrs, context.temp_allocator)) {
		return
	}
	im := make_test_image(.Rgba8, 4, 9, 5, true, 5)
	im.filter, im.wrap = .Linear, {.Repeat, .Repeat}
	words: [2][16 * 4 * 4]u32
	Cs_Push :: struct { v: u64, s: u32, smp: u32 }
	for jit in 0 ..< 2 {
		saved := cm.program.jit_body
		if jit == 1 {
			cm.program.jit_body = nil
		}
		vp, sp := span_of(words[jit][:])
		push := Cs_Push{v = vp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
		run_compute(&cm.program, mem.ptr_to_bytes(&push), {2, 2, 1}, temp_scratch(), {spans = {sp}, textures = {im}, samplers = OPLAT_SAMPLERS[:]})
		cm.program.jit_body = saved
	}
	testing.expect(t, words[0] == words[1])
	got := transmute([16 * 4][4]f32)words[0]
	for y in 0 ..< 4 {
		for x in 0 ..< 16 {
			uv := [2]f32{f32(x), f32(y)} * [2]f32{0.173, 0.291} - 0.4
			want := ref_bound_sample(&im, uv.x, uv.y, f32(x) * 0.37) + ref_bound_fetch_texel(&im, x - 1, y - 1, y % 3)
			testing.expectf(t, got[y * 16 + x] == want, "compute (%d, %d): got %v, want %v", x, y, got[y * 16 + x], want)
		}
	}
}

@(private = "file")
ref_bound_fetch_texel :: proc(im: ^Channel_Image, x, y, l: int) -> [4]f32 {
	if l < 0 || l > len(im.levels) {
		return {}
	}
	_, w, h, _ := ref_level(im, l)
	if x < 0 || x >= w || y < 0 || y >= h {
		return {}
	}
	res := [4]f32{0, 0, 0, 1}
	for k in 0 ..< ref_comps(im) {
		res[k] = f32(ref_stored(im, l, x, y, k) / ref_unorm(im.format))
	}
	return res
}

@(test)
test_channel_image_ensure_levels :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [16]u8{}
	lv := [1]Channel_Level{{texels = px[:4], width = 1, height = 2}}
	testing.expect_assert_message(t, "oksl: Channel_Level l must be max(width >> l, 1) x max(height >> l, 1)")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba8, pixels = px[:], width = 2, height = 2, levels = lv[:]}})
}

@(test)
test_channel_image_ensure_level_short :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [16]u8{}
	lv := [1]Channel_Level{{texels = px[:3], width = 1, height = 1}}
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba8, pixels = px[:], width = 2, height = 2, levels = lv[:]}})
}

@(test)
test_channel_image_ensure_too_many_levels :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := make([]u8, 1 << 16, context.temp_allocator)
	lv := make([]Channel_Level, 16, context.temp_allocator)
	for &l, i in lv {
		l = {texels = px[:], width = max((1 << 16) >> uint(i + 1), 1), height = 1}
	}
	testing.expect_assert_message(t, "oksl: Channel_Image has more than 16 levels")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Gray8, pixels = px[:], width = 1 << 16, height = 1, levels = lv[:]}})
}

@(test)
test_channel_image_ensure_format :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]u8{}
	testing.expect_assert_message(t, "oksl: invalid Channel_Image.format")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = Channel_Format(9), pixels = px[:], width = 1, height = 1}})
}

@(test)
test_channel_image_ensure_wrap :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]u8{}
	texs := [1]Channel_Image{{format = .Rgba8, pixels = px[:], width = 1, height = 1}}
	smps := [1]Gpu_Sampler{{filter = .Linear, wrap = {.Clamp, Channel_Wrap(2)}}}
	push := [4]u32{0, 0, 0, 0}
	testing.expect_assert_message(t, "oksl: invalid Channel_Image.wrap")
	run_f32(&m.program, slice.to_bytes(push[:]), 0, 0, nil, temp_scratch(), {textures = texs[:], samplers = smps[:]})
}

@(test)
test_channel_image_ensure_stride :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [64]u8{}
	testing.expect_assert_message(t, "oksl: Channel_Image.stride must be 0 or a multiple of the texel size, at least width texels")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba8, pixels = px[:], width = 2, height = 2, stride = 10}})
}

// A stride that is a whole number of texels but shorter than a row.
@(test)
test_channel_image_ensure_stride_short :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [64]u8{}
	testing.expect_assert_message(t, "oksl: Channel_Image.stride must be 0 or a multiple of the texel size, at least width texels")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba8, pixels = px[:], width = 2, height = 2, stride = 4}})
}

// texelFetch in the Shadertoy profile reads row max_y - y of its level,
// in the general fetch paths (byte formats, and F32 with levels): every
// texel of levels 0-2 of a 7 x 5 chain and some out of range, in both
// engines, against the image's bytes.
@(test)
test_bound_channel_shadertoy_fetch :: proc(t: ^testing.T) {
	SRC :: `void mainImage(out vec4 c, in vec2 fc) {
    int i = int(fc.x);
    c = texelFetch(iChannel0, ivec2(i % 8 - 1 + (i / 8) % 2, (i / 8) % 6), (i / 48) % 3);
}`
	g, gerrs, gok := compile_program({
		sources = #partial {.Buffer_A = SRC, .Image = "void mainImage(out vec4 c, in vec2 fc) { c = texelFetch(iChannel0, ivec2(fc), 0); }"},
		channels = #partial {.Buffer_A = {0 = {.External, 0}}, .Image = {0 = {.Buffer, u8(Pass_Kind.Buffer_A)}}},
	})
	defer destroy_program(g)
	if !testing.expectf(t, gok, "graph compile failed:\n%s", format_errors(gerrs, context.temp_allocator)) {
		return
	}
	bm := g.passes[0].module
	N :: 144
	block := alloc_block(max(bm.block_size, 16))
	write_builtins(block, {resolution = {N, 1, 1}})
	for format in ([2]Channel_Format{.Rgba8, .F32}) {
		im := make_test_image(format, 4, 7, 5, true, 13)
		for jit in ([2]bool{true, false}) {
			out := make([][4]f32, N, context.temp_allocator)
			if jit {
				run_f32_fixed(bm, block, N, 1, out, {im})
			} else {
				run_f32_interp_fixed(bm, block, N, 1, out, {im})
			}
			for i in 0 ..< N {
				x, y, l := i % 8 - 1 + (i / 8) % 2, (i / 8) % 6, (i / 48) % 3
				h := 5 if l == 0 else im.levels[l - 1].height
				want := ref_bound_fetch_texel(&im, x, h - 1 - y, l)
				testing.expectf(t, transmute([4]u32)out[i] == transmute([4]u32)want, "%v jit=%v texel (%d, %d) level %d: got %v, want %v", format, jit, x, y, l, out[i], want)
			}
		}
	}
}

// A copy of `im` (one level) with its texels `off` bytes into a 4-byte
// aligned buffer whose other bytes are a sentinel pattern: guards before
// and after the rows and in a stride's padding, read by nothing in range.
@(private = "file")
guarded_image :: proc(im: Channel_Image, off: int) -> Channel_Image {
	out := im
	GUARD :: 64
	src := slice.to_bytes(im.data) if im.format == .F32 else im.pixels
	n := GUARD + off + len(src) + GUARD
	buf := slice.to_bytes(make([]u32, (n + 3) / 4, context.temp_allocator))[:n]
	for &b, i in buf {
		b = u8(0xA5 ~ i * 37)
	}
	tb := channel_texel_bytes(im.format, im.components if im.format == .F32 else (4 if im.format == .Rgba8 || im.format == .Rgba16f else 1))
	pitch := im.stride if im.stride != 0 else im.width * tb
	dst := buf[GUARD + off:][:len(src)]
	for y in 0 ..< im.height {
		copy(dst[y * pitch:][:im.width * tb], src[y * pitch:][:im.width * tb])
	}
	if im.format == .F32 {
		out.data = slice.reinterpret([]f32, dst)
	} else {
		out.pixels = dst
	}
	return out
}

// texelFetch of one level of a 2D image (fetch_route its format: the
// interpreter's fetch_bound_one, the JIT's inline fetch_one) against the
// image's bytes, bit for bit (NaN canonical, as every output): every
// format and F32's component counts, each subset of components the
// shader keeps, coordinates in range, at the edges and out of range on
// either axis (signed and unsigned extremes), lods 0, out of range and
// negative, 1 x 1, odd, wide and tall images with tight and padded rows,
// texels 0 to 3 bytes off a dword (Gray8; Rgba8 1 and 3, Gray16 and
// Rgba16f 2), sentinels around and between the rows, every half (NaN and infinities included), the JIT with F16C and
// without (per compile) and the interpreter; and the Shadertoy flip, a
// 1-layer sampler2DArray's layer out of range, and which images take the
// route.
@(test)
test_bound_fetch_one :: proc(t: ^testing.T) {
	FRAG :: `#version 310 es
precision highp float;
push P {
    readonly ivec4* q;
    texture2D s;
} p;
layout(location = 0) out vec4 o;
void main() {
    ivec4 c = p.q[int(gl_FragCoord.y) * 32 + int(gl_FragCoord.x)];
    vec4 t = texelFetch(p.s, c.xy, c.z);
    o = `
	KEEP :: [7]string{"t", "vec4(t.x, 0.0, 0.0, 0.0)", "vec4(0.0, t.y, 0.0, 0.0)", "vec4(0.0, 0.0, t.z, 0.0)", "vec4(0.0, 0.0, 0.0, t.w)", "vec4(t.x, 0.0, 0.0, t.w)", "vec4(0.0, t.y, t.z, 0.0)"}
	MASKS :: [7]u8{0xF, 1, 2, 4, 8, 9, 6}
	progs: [len(KEEP)]^Module
	defer for m in progs {
		if m != nil {
			destroy(m)
		}
	}
	for e, i in KEEP {
		m, errs, ok := compile(strings.concatenate({FRAG, e, ";\n}"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment})
		progs[i] = m
		if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
			return
		}
	}
	canon :: proc(v: [4]f32) -> [4]u32 {
		w := transmute([4]u32)v
		for &x in w {
			if (x & 0x7fff_ffff) > 0x7f80_0000 {
				x = 0x7fc0_0000
			}
		}
		return w
	}
	// Each image's queries: x and y at and around 0 and the edges and at
	// the signed and unsigned extremes, a third of them at lods out of
	// range, then every texel (at most 16,384) at lod 0.
	queries :: proc(w, h: int) -> [][4]i32 {
		q := make([dynamic][4]i32, context.temp_allocator)
		xs := [?]i32{min(i32), -1, 0, 1, i32(w / 2), i32(w - 1), i32(w), i32(w + 1), max(i32)}
		ys := [?]i32{min(i32), -1, 0, 1, i32(h / 2), i32(h - 1), i32(h), i32(h + 1), max(i32)}
		lods := [?]i32{0, 1, -1, max(i32), min(i32)}
		for x in xs {
			for y in ys {
				for l in lods {
					append(&q, [4]i32{x, y, l, 0})
				}
			}
		}
		n := min(w * h, 16384)
		for i in 0 ..< n {
			k := i * (w * h) / n
			append(&q, [4]i32{i32(k % w), i32(k / w), 0, 0})
		}
		for len(q) % 32 != 0 {
			append(&q, [4]i32{0, 0, 0, 0})
		}
		return q[:]
	}
	Case :: struct {
		format:       Channel_Format,
		comps, w, h:  int,
		seed:         u32, // odd: rows padded
		off:          int, // texels this many bytes into their buffer
	}
	cases := [?]Case{
		{.F32, 1, 7, 5, 1, 0}, {.F32, 2, 7, 5, 2, 0}, {.F32, 4, 7, 5, 3, 0}, {.F32, 4, 1, 1, 4, 0}, {.F32, 2, 1000, 2, 5, 4},
		{.Rgba8, 4, 7, 5, 1, 0}, {.Rgba8, 4, 1, 1, 2, 1}, {.Rgba8, 4, 1000, 2, 3, 3}, {.Rgba8, 4, 2, 600, 4, 0},
		{.Gray8, 1, 7, 5, 1, 1}, {.Gray8, 1, 1, 1, 2, 3}, {.Gray8, 1, 1001, 3, 3, 2}, {.Gray8, 1, 5, 9, 4, 0},
		{.Gray16, 1, 7, 5, 1, 2}, {.Gray16, 1, 1, 1, 2, 0}, {.Gray16, 1, 999, 2, 3, 2}, {.Gray16, 1, 3, 7, 4, 0},
		{.Rgba16f, 4, 7, 5, 1, 2}, {.Rgba16f, 4, 1, 1, 2, 0}, {.Rgba16f, 4, 1000, 2, 3, 6}, {.Rgba16f, 4, 128, 128, 4, 0},
	}
	for c in cases {
		im := guarded_image(make_test_image(c.format, c.comps, c.w, c.h, false, c.seed), c.off)
		// The texels exactly c.off & 3 bytes off a dword.
		texels := uintptr(raw_data(im.data)) if c.format == .F32 else uintptr(raw_data(im.pixels))
		testing.expectf(t, int(texels & 3) == c.off & 3, "%v %d x %d: texels %d bytes off a dword, want %d", c.format, c.w, c.h, texels & 3, c.off & 3)
		if c.format == .Rgba16f && c.w * c.h == 16384 {
			// Every half once.
			h := slice.reinterpret([]u16, im.pixels)
			for &v, i in h {
				v = u16(i)
			}
		}
		q := queries(c.w, c.h)
		qp, qsp := span_of(q)
		Fetch_Push :: struct { q: u64, s: u32 }
		fpush := Fetch_Push{q = qp, s = 0}
		rows := len(q) / 32
		want := make([][4]u32, len(q), context.temp_allocator)
		for e, i in q {
			if e.z == 0 {
				want[i] = canon(ref_bound_fetch_texel(&im, int(e.x), int(e.y), 0))
			}
		}
		for m, mi in progs {
			masks := MASKS
			keep := masks[mi]
			// The JIT with F16C (where the CPU has it) and without, then
			// the interpreter.
			for engine in 0 ..< 3 {
				out := make([][4]f32, len(q), context.temp_allocator)
				opts := Run_Options{textures = {im}, spans = {qsp}}
				if engine < 2 {
					jit_destroy(&m.program)
					jit_compile(&m.program, true, engine == 0)
					run_f32(&m.program, mem.ptr_to_bytes(&fpush), 32, rows, out, temp_scratch(), opts)
				} else {
					run_f32_interp(&m.program, mem.ptr_to_bytes(&fpush), 32, rows, out, temp_scratch(), opts)
				}
				bad := 0
				for i in 0 ..< len(q) {
					wv := want[i]
					for k in 0 ..< 4 {
						if (keep & (1 << uint(k))) == 0 {
							wv[k] = 0
						}
					}
					if canon(out[i]) != wv {
						if bad < 4 {
							testing.expectf(t, false, "%v x%d %d x %d (off %d) keep %x engine %d query %v: got %v (%8x), want %8x", c.format, c.comps, c.w, c.h, c.off, keep, engine, q[i], out[i], transmute([4]u32)out[i], wv)
						}
						bad += 1
					}
				}
			}
		}
	}

	// Which images take the route: one level and one layer, any format.
	px := make([]u8, 64 * 8, context.temp_allocator)
	lv := [1]Channel_Level{{texels = px[:32], width = 2, height = 2}}
	chans: [4]Chan_Img
	fill_chan_imgs(chans[:], {
		{format = .Rgba16f, pixels = px[:4 * 4 * 8], width = 4, height = 4},
		{format = .Rgba8, pixels = px[:4 * 4 * 4], width = 4, height = 4, levels = lv[:1]},
		{format = .Gray8, pixels = px[:4 * 4 * 2], width = 4, height = 4, layers = 2},
		{format = .Gray16, pixels = px[:4 * 4 * 2], width = 4, height = 4, layers = 1},
	})
	testing.expect_value(t, chans[0].fetch_route, u8(Channel_Format.Rgba16f))
	testing.expect_value(t, chans[1].fetch_route, FETCH_GENERAL)
	testing.expect_value(t, chans[2].fetch_route, FETCH_GENERAL)
	testing.expect_value(t, chans[3].fetch_route, u8(Channel_Format.Gray16))

	// A sampler2DArray with one layer: layer p.z out of range reads 0.
	ARR :: `#version 310 es
precision highp float;
push P {
    readonly ivec4* q;
    texture2DArray s;
} p;
layout(location = 0) out vec4 o;
void main() {
    ivec4 c = p.q[int(gl_FragCoord.x)];
    o = texelFetch(p.s, c.xyw, c.z);
}`
	ma, aerrs, aok := compile(ARR, {profile = .Glsl, stage = .Fragment})
	defer destroy(ma)
	if testing.expectf(t, aok, "compile failed:\n%s", format_errors(aerrs, context.temp_allocator)) {
		Arr_Push :: struct { q: u64, s: u32 }
		for format in ([3]Channel_Format{.Rgba8, .Gray8, .Rgba16f}) {
			im := make_test_image(format, 4 if format != .Gray8 else 1, 3, 2, false, 7)
			im.layers = 1
			q: [32][4]i32
			for &e, i in q {
				e = {i32(i % 4) - 1, i32(i / 4 % 3), 0, i32(i / 12) - 1}
			}
			qp, qsp := span_of(q[:])
			apush := Arr_Push{q = qp, s = 0}
			for jit in ([2]bool{true, false}) {
				out := make([][4]f32, 32, context.temp_allocator)
				opts := Run_Options{textures = {im}, spans = {qsp}}
				if jit {
					run_f32(&ma.program, mem.ptr_to_bytes(&apush), 32, 1, out, temp_scratch(), opts)
				} else {
					run_f32_interp(&ma.program, mem.ptr_to_bytes(&apush), 32, 1, out, temp_scratch(), opts)
				}
				for e, i in q {
					want := ref_bound_fetch_texel(&im, int(e.x), int(e.y), 0) if e.w == 0 else {}
					testing.expectf(t, canon(out[i]) == canon(want), "array %v jit=%v %v: got %v, want %v", format, jit, e, out[i], want)
				}
			}
		}
	}

	// The Shadertoy flip on the route: row max_y - y.
	SRC :: `void mainImage(out vec4 c, in vec2 fc) {
    int i = int(fc.x);
    c = texelFetch(iChannel0, ivec2(i % 9 - 1, (i / 9) % 7 - 1), (i / 63) % 2);
}`
	g, gerrs, gok := compile_program({
		sources = #partial {.Buffer_A = SRC, .Image = "void mainImage(out vec4 c, in vec2 fc) { c = texelFetch(iChannel0, ivec2(fc), 0); }"},
		channels = #partial {.Buffer_A = {0 = {.External, 0}}, .Image = {0 = {.Buffer, u8(Pass_Kind.Buffer_A)}}},
	})
	defer destroy_program(g)
	if !testing.expectf(t, gok, "graph compile failed:\n%s", format_errors(gerrs, context.temp_allocator)) {
		return
	}
	bm := g.passes[0].module
	p := &bm.program
	N :: 126
	block := alloc_block(max(bm.block_size, 16))
	write_builtins(block, {resolution = {N, 1, 1}})
	for format in Channel_Format {
		im := make_test_image(format, 4 if format == .F32 || format == .Rgba8 || format == .Rgba16f else 1, 7, 5, false, 13)
		for engine in 0 ..< 3 {
			out := make([][4]f32, N, context.temp_allocator)
			if engine < 2 {
				jit_destroy(p)
				jit_compile(p, true, engine == 0)
				run_f32_fixed(bm, block, N, 1, out, {im})
			} else {
				run_f32_interp_fixed(bm, block, N, 1, out, {im})
			}
			for i in 0 ..< N {
				x, y, l := i % 9 - 1, (i / 9) % 7 - 1, (i / 63) % 2
				want := ref_bound_fetch_texel(&im, x, 4 - y, l)
				testing.expectf(t, canon(out[i]) == canon(want), "%v engine %d texel (%d, %d) level %d: got %v, want %v", format, engine, x, y, l, out[i], want)
			}
		}
	}
}

// The one-level fetches' decode of every half against f16_to_f32 bit for
// bit, NaN payloads included (no output shows them: every NaN reaching the
// host is canonical): the interpreter's half8_bits, and the JIT's
// fetch_one, F16C's (where the CPU has it) and x_half's, through the
// emitted code itself; and jit_compile's f16c choosing between them.
@(test)
test_fetch_one_halves :: proc(t: ^testing.T) {
	bad8 := 0
	for base := 0; base < 65536; base += 8 {
		h := Simd_U8{0, 1, 2, 3, 4, 5, 6, 7} + Simd_U8(u32(base))
		got := transmute([8]u32)half8_bits(h)
		for l in 0 ..< 8 {
			want := transmute(u32)f16_to_f32(u16(base + l))
			if got[l] != want {
				if bad8 < 4 {
					testing.expectf(t, false, "half8_bits(%04x): %08x, f16_to_f32 %08x", base + l, got[l], want)
				}
				bad8 += 1
			}
		}
	}
	testing.expectf(t, bad8 == 0, "half8_bits: %d halves differ", bad8)
	when JIT_X64 {
		if !jit_ready {
			return
		}
		halves := make([]u16, 65536, context.temp_allocator)
		for &h, i in halves {
			h = u16(i)
		}
		im := Channel_Image{format = .Rgba16f, pixels = slice.to_bytes(halves), width = 128, height = 128}
		chans: [1]Chan_Img
		fill_chan_imgs(chans[:], {im})
		for f16c in ([2]bool{true, false}) {
			if f16c && !jit_f16c_ready {
				continue
			}
			// fetch(img, in = [x, y, lod] lanes, out = [4] lanes) through
			// emit_chan_fetch_one.
			buf := make([dynamic]u8, context.temp_allocator)
			emit_bytes(&buf, 0x41, 0x56)       // push r14
			emit_bytes(&buf, 0x49, 0xBE)       // movabs r14, &jit_tables
			emit_u64(&buf, u64(uintptr(&jit_tables)))
			for r in u8(0) ..< 3 {
				x_ld(&buf, r, GPR_RSI, i32(r) * 32)
			}
			emit_bytes(&buf, 0x48, 0x8B) // mov rsi, [rdi + ptr]
			emit_modrm_mem(&buf, GPR_RSI, GPR_RDI, OFF_CHAN_PTR)
			calls := make([dynamic]int, context.temp_allocator) // the general route's, not taken
			emit_chan_fetch_one(&buf, &calls, 0xF, false, f16c)
			for r in u8(0) ..< 4 {
				x_st(&buf, GPR_RDX, i32(r) * 32, r)
			}
			emit_bytes(&buf, 0xC5, 0xF8, 0x77) // vzeroupper
			emit_bytes(&buf, 0x41, 0x5E, 0xC3) // pop r14; ret
			mem, err := virtual.reserve_and_commit(uint(len(buf)))
			if !testing.expect(t, err == .None) {
				return
			}
			defer virtual.release(raw_data(mem), len(mem))
			copy(mem, buf[:])
			testing.expect(t, virtual.protect(raw_data(mem), len(mem), {.Read, .Execute}))
			fetch := (proc "c" (img: ^Chan_Img, in_: ^[3][8]u32, out: ^[4][8]u32))(rawptr(raw_data(mem)))
			bad := 0
			for base := 0; base < 16384; base += 8 {
				in_: [3][8]u32
				for l in 0 ..< 8 {
					in_[0][l], in_[1][l] = u32((base + l) % 128), u32((base + l) / 128)
				}
				out: [4][8]u32
				fetch(&chans[0], &in_, &out)
				for l in 0 ..< 8 {
					for k in 0 ..< 4 {
						h := halves[(base + l) * 4 + k]
						if out[k][l] != transmute(u32)f16_to_f32(h) {
							if bad < 4 {
								testing.expectf(t, false, "f16c=%v half %04x: %08x, f16_to_f32 %08x", f16c, h, out[k][l], transmute(u32)f16_to_f32(h))
							}
							bad += 1
						}
					}
				}
			}
			testing.expectf(t, bad == 0, "f16c=%v: %d halves differ", f16c, bad)
		}
		// vcvtph2ps ymm (c4 e2 7d 13) in a compile with f16c, where the CPU
		// has it, and in none without.
		m, errs, ok := compile("#version 310 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(gl_FragCoord.xy), 0); }", {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
			return
		}
		count :: proc(code: []u8) -> (n: int) {
			for i in 0 ..< len(code) - 3 {
				if code[i] == 0xC4 && code[i + 1] == 0xE2 && code[i + 2] == 0x7D && code[i + 3] == 0x13 {
					n += 1
				}
			}
			return
		}
		jit_destroy(&m.program)
		jit_compile(&m.program, true, true)
		with := count(m.program.jit_mem)
		jit_destroy(&m.program)
		jit_compile(&m.program, true, false)
		without := count(m.program.jit_mem)
		testing.expectf(t, without == 0 && (with == 4) == jit_f16c_ready, "vcvtph2ps: %d with f16c, %d without (F16C %v)", with, without, jit_f16c_ready)
	}
}

@(test)
test_channel_image_ensure_gray16_align :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	words := [2]u32{}
	px := ([^]u8)(&words)[1:5]
	testing.expect_assert_message(t, "oksl: Channel_Image Gray16 and Rgba16f texels must be 2-byte aligned")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Gray16, pixels = px, width = 2, height = 1}})
}

@(test)
test_channel_image_ensure_rgba16f_align :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	words := [4]u32{}
	px := ([^]u8)(&words)[1:9]
	testing.expect_assert_message(t, "oksl: Channel_Image Gray16 and Rgba16f texels must be 2-byte aligned")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba16f, pixels = px, width = 1, height = 1}})
}

// An F32 level's texels come as bytes: they must be 4-byte aligned.
@(test)
test_channel_image_ensure_f32_level_align :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	data := [2]f32{}
	words := [2]u32{}
	lv := [1]Channel_Level{{texels = ([^]u8)(&words)[2:6], width = 1, height = 1}}
	testing.expect_assert_message(t, "oksl: Channel_Level F32 texels must be 4-byte aligned")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .F32, data = data[:], components = 1, width = 2, height = 1, levels = lv[:]}})
}

@(test)
test_channel_image_ensure_f32_pixels :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]u8{}
	testing.expect_assert_message(t, "oksl: an F32 Channel_Image takes its texels in data, not pixels")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .F32, pixels = px[:], width = 1, height = 1, components = 1}})
}

@(test)
test_channel_image_ensure_byte_data :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]f32{}
	testing.expect_assert_message(t, "oksl: a byte-format Channel_Image takes its texels in pixels, not data")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Rgba8, data = px[:], width = 1, height = 1}})
}

@(test)
test_channel_image_ensure_byte_comps :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]u8{}
	testing.expect_assert_message(t, "oksl: Channel_Image.components must be 0 or the format's")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .Gray8, pixels = px[:], width = 1, height = 1, components = 4}})
}

// Repeat at whole multiples of the size: u = k reads texel 0, where
// g * (1 / n) lands just below k (n = 49, k = 1, 2, 3 ...).
@(test)
test_bound_channel_repeat_whole :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
uniform sampler2D s;
layout(location = 0) out vec4 o;
void main() {
    vec2 p = floor(gl_FragCoord.xy) - 8.0;
    o = textureLod(s, p, 0.0) + textureLod(s, p * 0.5 + vec2(0.0, 0.25), 0.0);
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	for n in ([3]int{49, 98, 1003}) {
		im := make_test_image(.Gray8, 1, n, 7, false, 4)
		im.wrap = {.Repeat, .Repeat}
		outs: [2][][4]f32
		for &o in outs {
			o = make([][4]f32, 24 * 24, context.temp_allocator)
		}
		run_f32_fixed(m, nil, 24, 24, outs[0], {im})
		run_f32_interp_fixed(m, nil, 24, 24, outs[1], {im})
		a, b := slice.reinterpret([]u32, outs[0]), slice.reinterpret([]u32, outs[1])
		for i in 0 ..< len(a) {
			if a[i] != b[i] {
				testing.expectf(t, false, "n %d word %d: jit %08x vm %08x", n, i, a[i], b[i])
				break
			}
		}
		for y in 0 ..< 24 {
			for x in 0 ..< 24 {
				p := [2]f32{f32(x) - 8.0, f32(y) - 8.0}
				want := ref_bound_sample(&im, p.x, p.y, 0) + ref_bound_sample(&im, p.x * 0.5, p.y * 0.5 + 0.25, 0)
				if transmute([4]u32)outs[0][y * 24 + x] != transmute([4]u32)want {
					testing.expectf(t, false, "n %d (%d, %d): got %v, rule %v", n, x, y, outs[0][y * 24 + x], want)
					break
				}
			}
		}
	}
}

// bilinear_sub's f32 axes with FMA (sides up to 32768) against its f64
// ones and the interpreter, bit for bit: coordinates at, one and two ulps
// around, the points where 256 * u * n - 128 is whole or a half (the floor
// and round-to-even fix-ups), and 0, 1, -0, past the edges, tiny, NaN and
// +-inf, on each axis, for sides on both sides of 32768 (past 65535 the f32
// products aren't exact).
@(test)
test_bound_channel_lin_fma :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
push P {
    readonly vec4* q;
    texture2D s;
    sampler smp;
} p;
layout(location = 0) out vec4 o;
void main() {
    ivec2 p_xy = ivec2(gl_FragCoord.xy);
    vec4 c = p.q[p_xy.y * 64 + p_xy.x];
    o = textureLod(p.s, p.smp, c.xy, 0.0) + textureLod(p.s, p.smp, c.zw, 0.0) * 1000.0;
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	Lin_Push :: struct { q: u64, s: u32, smp: u32 }
	SPECIAL := [?]u32{0, 0x80000000, 0x3f800000, 0x3f800001, 0xbf800000, 0x40000000, 1, 0x00800000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00001, 0x7f7fffff, 0x3f7fffff, 0x3effffff, 0x3f000000}
	outs: [3][][4]f32
	for &o in outs {
		o = make([][4]f32, 64 * 64, context.temp_allocator)
	}
	found := 0
	for n in ([10]int{1, 3, 37, 1003, 1920, 32767, 32768, 32769, 40000, 100000}) {
		// The floor fix-up's cases: c whose f32 product with N = 256n
		// rounds up to 256m + 128 (T = 256m), the index's step.
		crit := make([dynamic]u32, 0, 64, context.temp_allocator)
		N := f32(256 * n)
		for mm in 0 ..= n {
			K := f64(256 * mm + 128)
			c0 := transmute(u32)f32(K / f64(N))
			for d in u32(0) ..< 4 {
				c := transmute(f32)(c0 - d)
				if c * N == f32(K) && f64(c) * f64(N) < K && len(crit) < 1024 {
					append(&crit, c0 - d)
				}
			}
		}
		found += len(crit)
		for ax in 0 ..< 2 {
			im := make_test_image(.F32, 1, n if ax == 0 else 3, 3 if ax == 0 else n, false, u32(n))
			im.filter = .Linear
			q := make([][4]f32, 64 * 64, context.temp_allocator)
			state := u32(n * 7 + ax)
			for &e, i in q {
				state = state * 1664525 + 1013904223
				// T = 256 * c * n - 128 at j / 2 (j even: whole; odd: a half).
				j := int(state >> 8) % (512 * n + 1)
				c := (f64(j) * 0.5 + 128) / (256 * f64(n))
				bits := transmute(u32)f32(c) + u32(i % 5) - 2
				if i < len(SPECIAL) {
					bits = SPECIAL[i]
				} else if i - len(SPECIAL) < len(crit) {
					bits = crit[i - len(SPECIAL)]
				} else if i >= 3072 {
					// Consecutive floats below 1: past 65535, q's ulp
					// passes 1 and e can't fix floor(q) up.
					bits = 0x3f7ff000 + u32(i - 3072)
				}
				// The other axis at a random point.
				other := f32(state >> 9) / f32(1 << 23)
				a := transmute(f32)bits
				b := transmute(f32)(bits + 1)
				e = {a, other, b, other} if ax == 0 else {other, a, other, b}
			}
			qp, qsp := span_of(q[:])
			lpush := Lin_Push{q = qp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
			lopts := Run_Options{textures = {im}, samplers = OPLAT_SAMPLERS[:], spans = {qsp}}
			for fma in ([2]bool{true, false}) {
				jit_destroy(&m.program)
				jit_compile(&m.program, fma)
				run_f32(&m.program, mem.ptr_to_bytes(&lpush), 64, 64, outs[0] if fma else outs[1], temp_scratch(), lopts)
			}
			run_f32_interp(&m.program, mem.ptr_to_bytes(&lpush), 64, 64, outs[2], temp_scratch(), lopts)
			a, b, c := slice.reinterpret([]u32, outs[0]), slice.reinterpret([]u32, outs[1]), slice.reinterpret([]u32, outs[2])
			for i in 0 ..< len(a) {
				if a[i] != b[i] || b[i] != c[i] {
					testing.expectf(t, false, "n %d axis %d word %d (coords %v): fma %08x f64 %08x vm %08x", n, ax, i, q[i / 4], a[i], b[i], c[i])
					break
				}
			}
			// Small sizes against the rule in Odin too, so a build
			// without the JIT checks the interpreter's clamped F32 path.
			if n <= 37 {
				for e, pix in q {
					want := canon_v4(ref_bound_sample(&im, e.x, e.y, 0) + ref_bound_sample(&im, e.z, e.w, 0) * 1000.0)
					if transmute([4]u32)outs[2][pix] != transmute([4]u32)want {
						testing.expectf(t, false, "n %d axis %d pix %d (coords %v): vm %v rule %v", n, ax, pix, e, outs[2][pix], want)
						break
					}
				}
			}
		}
	}
	testing.expectf(t, found > 0, "no coordinate reaches the floor fix-up")
}

// Per-level RGBA8/Gray8 linear taps, 1/2/3+ active mip levels, layered
// clamped FMA axes, partial comp_mask, Gray8 mis alignment, and F32x1/2/4
// whole-texel bilinear_sub: JIT vs interpreter bit for bit.
@(test)
test_bound_channel_fast_routes :: proc(t: ^testing.T) {
	Fast_Push :: struct { q: u64, s: u32, smp: u32 }
	run_and_cmp :: proc(t: ^testing.T, m: ^Module, w, h: int, qp: u64, qsp: Gpu_Span, im: Channel_Image, label: string, loc := #caller_location) {
		n := w * h
		out_jit := make([][4]f32, n, context.temp_allocator)
		out_vm := make([][4]f32, n, context.temp_allocator)
		fpush := Fast_Push{q = qp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
		opts := Run_Options{textures = {im}, samplers = OPLAT_SAMPLERS[:], spans = {qsp}}
		for fma in ([2]bool{false, true}) {
			jit_destroy(&m.program)
			jit_compile(&m.program, fma)
			run_f32(&m.program, mem.ptr_to_bytes(&fpush), w, h, out_jit, temp_scratch(), opts)
			run_f32_interp(&m.program, mem.ptr_to_bytes(&fpush), w, h, out_vm, temp_scratch(), opts)
			a, b := slice.reinterpret([]u32, out_jit), slice.reinterpret([]u32, out_vm)
			for i in 0 ..< len(a) {
				if a[i] != b[i] {
					testing.expectf(t, false, "%s (fma=%v) word %d: jit %08x != vm %08x", label, fma, i, a[i], b[i], loc = loc)
					return
				}
			}
		}
	}

	// 1. Queries covering exact wx/wy edges (0, 1, 128, 255, 256), out-of-range,
	//    NaN / +-inf / -0, and 1-level / 2-level / 3+-level mip patterns across 8 lanes.
	W :: 16
	H :: 10
	queries := make([][4]f32, W * H, context.temp_allocator)
	// Row 0: 1-level all lanes lod 0.0 (critical weights on 8x8 -> n=8: (m/2 + 128)/(256*8))
	// Row 1: 1-level all lanes lod 1.0 (mip 1)
	// Row 2: 2-level mix (wl=0 at L0, wl>0 at L0->L1, and wl=0 at L1)
	// Row 3: 2-level skipped gap (L0 and L2 only)
	// Row 4: 3+-level divergent (0.0, 0.3, 1.4, 2.7, 0.5, 1.0, 2.0, 3.2)
	// Row 5..7: critical weights/repeats/clamp out-of-range/NaN/+-inf/-0
	// Row 8..9: texture() implicit gradients (used in implicit-lod shader)
	seed := u32(0x9e3779b9)
	rnd :: proc(s: ^u32) -> u32 {
		s^ = s^ * 1664525 + 1013904223
		return s^
	}
	lods_r2 := [8]f32{0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 0.00390625, 0.99609375}
	lods_r3 := [8]f32{0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0}
	lods_r4 := [8]f32{0.0, 0.3, 1.4, 2.7, 0.5, 1.0, 2.0, 3.2}
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := y * W + x
			lane := (x & 3) + (y & 1) * 4
			u := (f32(x) + 0.125 * f32(lane)) / f32(W)
			v := (f32(y) + 0.25 * f32(lane)) / f32(H)
			lod := f32(0.0)
			layer := f32(x % 4) - 0.5
			switch y {
			case 0, 1:
				lod = 0.0 if (y & 2) == 0 else 1.0
				// Hit wx/wy near 0, 1, 128, 255, 256 on w=8.
				u = f32(f64(lane * 64 + (x & 3)) / (256.0 * 8.0))
				v = f32(f64(x * 128 + 128) / (256.0 * 8.0))
			case 2:
				lod = lods_r2[lane]
			case 3:
				lod = lods_r3[lane]
			case 4:
				lod = lods_r4[lane]
			case 5:
				lod = 1.0
				u = f32(rnd(&seed) % 500) / 100.0 - 1.5
				v = f32(rnd(&seed) % 500) / 100.0 - 1.5
			case 6:
				lod = f32(lane) * 0.4
				vals := [8]u32{0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x4040_0000}
				u = transmute(f32)vals[(x + y) & 7]
				v = transmute(f32)vals[(x * 3 + 1) & 7]
			case 7:
				lod = -0.5 if lane < 4 else 10.0
				u = (f32(lane) - 1.0) * 0.375
				v = (f32(x) - 3.0) * 0.25
			case:
				lod = 0.4
				u = f32(x) * 0.13 - 0.2
				v = f32(y) * 0.17 - 0.1
			}
			queries[i] = {u, v, lod, layer}
		}
	}
	qp, qsp := span_of(queries)

	// Extreme RGBA8 bytes (0, 1, 127, 128, 255) across 16x16 with full mip chain.
	extremes := [6]u8{0, 255, 1, 128, 127, 254}
	mk_rgba8 := proc(mips: bool, wrap: [2]Channel_Wrap, layers: int, extremes: []u8, s: ^u32) -> Channel_Image {
		w, h :: 16, 16
		n := w * h * layers
		px := make([][4]u8, n, context.temp_allocator)
		for &p, idx in px {
			p = {
				extremes[(idx + 0) % len(extremes)] if idx < 64 else u8(rnd(s)),
				extremes[(idx + 1) % len(extremes)] if idx < 64 else u8(rnd(s)),
				extremes[(idx + 2) % len(extremes)] if idx < 64 else u8(rnd(s)),
				extremes[(idx + 3) % len(extremes)] if idx < 64 else u8(rnd(s)),
			}
		}
		im := Channel_Image{pixels = slice.to_bytes(px), width = w, height = h, layers = layers, format = .Rgba8, filter = .Linear, wrap = wrap}
		if mips {
			nc := channel_level_count(w, h)
			lvs := make([]Channel_Level, nc - 1, context.temp_allocator)
			lw, lh := w, h
			for k in 0 ..< nc - 1 {
				lw, lh = max(lw >> 1, 1), max(lh >> 1, 1)
				lpx := make([][4]u8, lw * lh * layers, context.temp_allocator)
				for &lp in lpx {
					lp = {u8(rnd(s)), u8(rnd(s)), u8(rnd(s)), u8(rnd(s))}
				}
				lvs[k] = channel_level(lpx, lw, lh)
			}
			im.levels = lvs
		}
		return im
	}

	mk_gray8 := proc(mips: bool, wrap: [2]Channel_Wrap, mis: int, extremes: []u8, s: ^u32) -> Channel_Image {
		w, h :: 16, 16
		raw := make([]u8, w * h + 4, context.temp_allocator)
		for i in 0 ..< w * h {
			raw[mis + i] = extremes[i % len(extremes)] if i < 64 else u8(rnd(s))
		}
		im := Channel_Image{pixels = raw[mis:][:w * h], width = w, height = h, format = .Gray8, filter = .Linear, wrap = wrap}
		if mips {
			nc := channel_level_count(w, h)
			lvs := make([]Channel_Level, nc - 1, context.temp_allocator)
			lw, lh := w, h
			for k in 0 ..< nc - 1 {
				lw, lh = max(lw >> 1, 1), max(lh >> 1, 1)
				lraw := make([]u8, lw * lh + 4, context.temp_allocator)
				lmis := (mis + k + 1) & 3
				for j in 0 ..< lw * lh {
					lraw[lmis + j] = u8(rnd(s))
				}
				lvs[k] = {texels = lraw[lmis:][:lw * lh], width = lw, height = lh}
			}
			im.levels = lvs
		}
		return im
	}

	Mask_Case :: struct {
		name, swiz: string,
	}
	masks := [?]Mask_Case{
		{"rgba", "t"},
		{"r", "vec4(t.r, 0.0, 0.0, 1.0)"},
		{"ga", "vec4(0.0, t.g, 0.0, t.a)"},
		{"b", "vec4(0.0, 0.0, t.b, 1.0)"},
		{"rgb", "vec4(t.rgb, 1.0)"},
	}
	for mc in masks {
		src := fmt.tprintf("#version 310 es\nprecision highp float;\npush P {{\n    readonly vec4* q;\n    texture2D s;\n    sampler smp;\n}} p;\nout vec4 o;\nvoid main() {{\n    ivec2 px = ivec2(gl_FragCoord.xy);\n    vec4 c = p.q[px.y * %d + px.x];\n    vec4 t = textureLod(p.s, p.smp, c.xy, c.z);\n    o = %s;\n}}", W, mc.swiz)
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s: %s", mc.name, format_errors(errs, context.temp_allocator)) {
			continue
		}
		for mips in ([2]bool{false, true}) {
			for wrap in ([3][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Repeat}, {.Clamp, .Repeat}}) {
				im_rgba := mk_rgba8(mips, wrap, 1, extremes[:], &seed)
				run_and_cmp(t, m, W, H, qp, qsp, im_rgba, fmt.tprintf("rgba8_%s_mips%v_%v", mc.name, mips, wrap))
				im_gray := mk_gray8(mips, wrap, int(mc.name[0]) & 3, extremes[:], &seed)
				run_and_cmp(t, m, W, H, qp, qsp, im_gray, fmt.tprintf("gray8_%s_mips%v_%v", mc.name, mips, wrap))
			}
		}
	}

	// Layered sampler2DArray RGBA8 & Gray8 with mip chain (exercises Clamp+FMA+layers and Repeat).
	{
		arr_src := fmt.tprintf("#version 310 es\nprecision highp float;\npush P {{\n    readonly vec4* q;\n    texture2DArray s;\n    sampler smp;\n}} p;\nout vec4 o;\nvoid main() {{\n    ivec2 px = ivec2(gl_FragCoord.xy);\n    vec4 c = p.q[px.y * %d + px.x];\n    o = textureLod(p.s, p.smp, vec3(c.xy, c.w), c.z);\n}}", W)
		am, aerrs, aok := compile(arr_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(am)
		if testing.expectf(t, aok, "arr: %s", format_errors(aerrs, context.temp_allocator)) {
			for wrap in ([2][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Repeat}}) {
				im := mk_rgba8(true, wrap, 3, extremes[:], &seed)
				run_and_cmp(t, am, W, H, qp, qsp, im, fmt.tprintf("rgba8_array_%v", wrap))
			}
		}
	}

	// 2. F32x4 / F32x2 / F32x1 1-level Clamp Linear (`bilinear_sub`) whole-texel path + partial comp_mask.
	for mc in masks {
		src := fmt.tprintf("#version 310 es\nprecision highp float;\npush P {{\n    readonly vec4* q;\n    texture2D s;\n    sampler smp;\n}} p;\nout vec4 o;\nvoid main() {{\n    ivec2 px = ivec2(gl_FragCoord.xy);\n    vec4 c = p.q[px.y * %d + px.x];\n    vec4 t = textureLod(p.s, p.smp, c.xy, 0.0);\n    o = %s;\n}}", W, mc.swiz)
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "f32_%s: %s", mc.name, format_errors(errs, context.temp_allocator)) {
			continue
		}
		for comps in ([3]int{4, 2, 1}) {
			im := make_test_image(.F32, comps, 16, 16, false, u32(101 + comps))
			im.filter = .Linear
			im.data[0] = -0.0
			if comps == 4 {
				im.data[7] = 1234.5
				im.data[11] = -99.25
			}
			run_and_cmp(t, m, W, H, qp, qsp, im, fmt.tprintf("f32x%d_%s", comps, mc.name))
		}
	}
}

// Holds JIT (fma=false and fma=true) bit-identical to the interpreter across
// every linear-sampling branch: route 2 (interior pair-load vs seam, x/y
// slow_range triggers, partial comp_mask, lane masking, 1/2/3+ mips, layers,
// 32768/32769 size boundary, TwoProduct rounding edges, and padded/misaligned
// non-Rgba8 formats).
@(test)
test_bound_channel_linear_paths :: proc(t: ^testing.T) {
	W :: 4
	GROUPS :: 12
	H :: 2 * GROUPS
	N :: W * H
	LIN_MOD :: u32(1664525)

	Lin_Path_Push :: struct {
		q:    u64,
		s:    u32,
		smp:  u32,
		mode: u32,
	}

	find_crit :: proc(n: int, slot: int) -> f32 {
		nf := f64(256 * n)
		base_m := ((slot * 97 + 13) * max(n, 1)) / 257
		for step in 0 ..< 64 {
			mm := (base_m + step) % max(n + 1, 1)
			K := f64(256 * mm + 128)
			c0 := transmute(u32)f32(K / nf)
			for d in u32(0) ..< 4 {
				c := transmute(f32)(c0 - d)
				if c * f32(nf) == f32(K) && f64(c) * nf < K {
					return c
				}
			}
		}
		return f32((f64(slot * 3 + 1) + 0.5) / f64(max(n, 1)))
	}

	interior_coord :: proc(lane, n: int) -> f32 {
		if n <= 1 {
			fr := [8]f32{0.002, 0.25, 0.498, 0.5, 0.502, 0.75, 0.996, 0.998}
			return fr[lane & 7]
		}
		// Place floor(c * n - 0.5) inside [0, n - 2] with weights near 0, 1, 128, 255, 256.
		idx := ((lane * 5) % max(n - 1, 1))
		fr := [8]f64{0.001, 0.004, 0.498, 0.5, 0.502, 0.996, 0.999, 0.25}
		return f32((f64(idx) + 0.5 + fr[lane & 7]) / f64(n))
	}

	fill_queries :: proc(q: [][4]f32, w, h, nlay: int) {
		shifts := [8]f64{-3, 17, -100, 3276, -3276, 1, -1, 0}
		near_thresh := [8]u32{
			transmute(u32)f32(32767.998),
			transmute(u32)f32(-32767.998),
			0xb3d6bf95, // -1e-7
			0x80000000, // -0.0
			0x8e000000, // tiny negative
			0x0e000000, // tiny positive
			0xbf7fffff, // -0.99999994
			0x3f7fffff, //  0.99999994
		}
		slow_vals := [8]u32{
			transmute(u32)f32(32768.0),
			transmute(u32)f32(-32768.0),
			transmute(u32)f32(32768.5),
			0x4b189680, // 1e7
			0x7fc00000, // qNaN
			0xffc00001, // -qNaN
			0x7f800000, // +inf
			0xff800000, // -inf
		}
		seam_vals := [8]f32{-0.0, 0.0, 1.0, -5.25, 5.25, -0.25 / f32(max(w, 1)), 1.0 - 0.1 / f32(max(w, 1)), 0.1 / f32(max(w, 1))}
		lods_2 := [8]f32{0.0, 0.25, 0.5, 0.75, 0.99, 0.00390625, 0.99609375, 0.0}
		lods_3 := [8]f32{0.0, 0.3, 1.4, 2.7, 0.5, 1.0, 2.0, 3.2}
		for g in 0 ..< GROUPS {
			for dy in 0 ..< 2 {
				y := 2 * g + dy
				for x in 0 ..< W {
					px := y * W + x
					lane := ((x >> 1) << 2) + (dy << 1) + (x & 1)
					u := interior_coord(lane, w)
					v := interior_coord(lane + 3, h)
					lod := f32(0.0)
					layer := f32((lane % max(nlay + 2, 2)) - 1) + f32(lane - 3) * 0.15
					switch g {
					case 0: // Strict [0, 1] interior on all 8 lanes.
					case 1: // .Repeat shifted interior (stays |c| < 32768).
						u = f32(f64(u) + shifts[lane])
						v = f32(f64(v) + shifts[(lane + 3) & 7])
					case 2: // X-only seam in both SIMD halves (lanes 2 and 5).
						if lane == 2 {
							u = (f32(w) - 0.1) / f32(w)
						} else if lane == 5 {
							u = -0.1 / f32(w)
						} else if lane == 7 {
							u = 1.0
						}
					case 3: // Y-only seam in both SIMD halves (lanes 1 and 6).
						if lane == 1 {
							v = (f32(h) - 0.1) / f32(h)
						} else if lane == 6 {
							v = -0.1 / f32(h)
						} else if lane == 4 {
							v = 0.0
						}
					case 4: // Combined seam & clamp out-of-range (< 32768).
						u = seam_vals[lane]
						v = seam_vals[(lane * 3 + 1) & 7]
					case 5: // ax == 0 slow_range trigger while Y stays interior.
						u = transmute(f32)slow_vals[lane]
					case 6: // ax == 1 slow_range trigger after X succeeded.
						v = transmute(f32)slow_vals[lane]
					case 7: // TwoProduct exact critical points + +/-1 ulp + sign flips.
						cu := find_crit(w, lane)
						cv := find_crit(h, lane + 2)
						if (lane & 1) != 0 {
							cu = transmute(f32)(transmute(u32)cu + 1)
						}
						if (lane & 2) != 0 {
							cu = -cu
						}
						if (lane & 4) != 0 {
							cv = 1.0 - cv
						}
						u, v = cu, cv
					case 8: // Near-threshold Repeat & signed zero / denormal wraps.
						u = transmute(f32)near_thresh[lane]
						v = transmute(f32)near_thresh[(lane + 1) & 7]
					case 9: // Single-level mip 0 interior on multi-level images.
						lod = 0.0
					case 10: // 2-level mix, strictly interior even at L1 when w,h >= 4.
						u = interior_coord(lane, max(w / 2, 2))
						v = interior_coord(lane + 2, max(h / 2, 2))
						lod = lods_2[lane]
					case 11: // 3+ divergent mip levels with mixed interior and seams.
						lod = lods_3[lane]
						if (lane & 1) != 0 {
							u = seam_vals[lane]
						}
					}
					q[px] = {u, v, lod, layer}
				}
			}
		}
	}

	fill_pixels :: proc(buf: []u8, f: Channel_Format, s: ^u32) {
		ext := [6]u8{0, 1, 127, 128, 254, 255}
		if f == .Rgba16f {
			h := slice.reinterpret([]u16, buf)
			for &v, i in h {
				s^ = s^ * LIN_MOD + 1013904223
				mag := u16((s^ >> 16) & 0x3FFF) // finite exponent <= 15
				v = mag | u16((s^ & 1) << 15)
				if i < 12 {
					v = 0x3C00 if (i & 1) == 0 else 0xBC00
				}
			}
			return
		}
		if len(buf) >= 256 {
			words := slice.reinterpret([]u32, buf[:len(buf) &~ 3])
			for &w in words {
				s^ = s^ * LIN_MOD + 1013904223
				w = s^
			}
		} else {
			for &b, i in buf {
				s^ = s^ * LIN_MOD + 1013904223
				b = ext[i % len(ext)] if i < 24 else u8(s^ >> 24)
			}
		}
	}

	make_img :: proc(f: Channel_Format, comps, w, h, nlev, nlay, pad_tx, mis: int, wrap: [2]Channel_Wrap, s: ^u32, alloc := context.temp_allocator) -> (im: Channel_Image, backing: []u8) {
		tb := 4 if f == .Rgba8 else (1 if f == .Gray8 else (2 if f == .Gray16 else (8 if f == .Rgba16f else 4 * comps)))
		stride := w * tb + pad_tx * tb
		total_bytes := stride * h * max(nlay, 1)
		raw := make([]u8, mis + total_bytes + 16, alloc)
		if f == .F32 {
			im.stride = stride
			im.layer_stride = stride * h if nlay > 1 else 0
			fl := make([]f32, total_bytes / 4, alloc)
			for &v, i in fl {
				s^ = s^ * LIN_MOD + 1013904223
				v = f32(int(s^ >> 16) - 32768) / 4096.0
				if i == 0 {
					v = -0.0
				}
			}
			im.data = fl
			backing = slice.to_bytes(fl)
		} else {
			backing = raw
			px := raw[mis:][:total_bytes]
			fill_pixels(px, f, s)
			im.pixels = px
			im.stride = stride
			im.layer_stride = stride * h if nlay > 1 else 0
		}
		im.width = w
		im.height = h
		im.components = comps
		im.format = f
		im.filter = .Linear
		im.wrap = wrap
		im.layers = nlay if nlay > 1 else 0
		if nlev > 1 {
			lvs := make([]Channel_Level, nlev - 1, context.temp_allocator)
			lw, lh := w, h
			for l in 0 ..< nlev - 1 {
				lw, lh = max(lw >> 1, 1), max(lh >> 1, 1)
				lpad := (l + 1) & 1
				lstr := lw * tb + lpad * tb
				lmis := (mis + l + 1) & 3 if f == .Gray8 else ((mis + 2) & 2 if f == .Gray16 else 0)
				lraw := make([]u8, lmis + lstr * lh * max(nlay, 1) + 16, context.temp_allocator)
				lpx := lraw[lmis:][:lstr * lh * max(nlay, 1)]
				fill_pixels(lpx, f, s)
				lvs[l] = {
					texels       = lpx,
					width        = lw,
					height       = lh,
					stride       = lstr,
					layer_stride = lstr * lh if nlay > 1 else 0,
				}
			}
			im.levels = lvs
		}
		return im, backing
	}

	Mask_Case :: struct {
		name, swiz: string,
	}
	masks := [?]Mask_Case{
		{"rgba", "t"},
		{"r", "vec4(t.r, 0.0, 0.0, 1.0)"},
		{"ga", "vec4(0.0, t.g, 0.0, t.a)"},
		{"b", "vec4(0.0, 0.0, t.b, 1.0)"},
		{"rgb", "vec4(t.rgb, 1.0)"},
	}
	mods: [len(masks)]^Module
	defer for m in mods {
		if m != nil {
			destroy(m)
		}
	}
	for mc, mi in masks {
		src := fmt.tprintf("#version 310 es\nprecision highp float;\npush P {{\n    readonly vec4* q;\n    texture2D s;\n    sampler smp;\n    uint mode;\n}} p;\nlayout(location = 0) out vec4 o;\nvoid main() {{\n    ivec2 px = ivec2(gl_FragCoord.xy);\n    vec4 c = p.q[px.y * %d + px.x];\n    vec4 t = vec4(-3.0);\n    if (p.mode == 0u || (uint(px.x) & 1u) != 0u) {{\n        t = textureLod(p.s, p.smp, c.xy, c.z);\n    }}\n    o = %s;\n}}", W, mc.swiz)
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment, no_spirv = true, no_msl = true})
		if !testing.expectf(t, ok, "%s: %s", mc.name, format_errors(errs, context.temp_allocator)) {
			return
		}
		mods[mi] = m
	}

	arr_src := fmt.tprintf("#version 310 es\nprecision highp float;\npush P {{\n    readonly vec4* q;\n    texture2DArray s;\n    sampler smp;\n    uint mode;\n}} p;\nlayout(location = 0) out vec4 o;\nvoid main() {{\n    ivec2 px = ivec2(gl_FragCoord.xy);\n    vec4 c = p.q[px.y * %d + px.x];\n    o = textureLod(p.s, p.smp, vec3(c.xy, c.w), c.z);\n}}", W)
	arr_m, arr_errs, arr_ok := compile(arr_src, {profile = .Glsl, stage = .Fragment, no_spirv = true, no_msl = true})
	defer destroy(arr_m)
	if !testing.expectf(t, arr_ok, "arr: %s", format_errors(arr_errs, context.temp_allocator)) {
		return
	}

	queries := make([][4]f32, N, context.temp_allocator)
	out_jit := make([][4]f32, N, context.temp_allocator)
	out_vm := make([][4]f32, N, context.temp_allocator)

	cmp_case :: proc(t: ^testing.T, m: ^Module, im: Channel_Image, q: [][4]f32, out_jit, out_vm: [][4]f32, mode: u32, label: string, loc := #caller_location) -> bool {
		fill_queries(q, im.width, im.height, max(im.layers, 1))
		qp, qsp := span_of(q)
		fpush := Lin_Path_Push{q = qp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap), mode = mode}
		opts := Run_Options{textures = {im}, samplers = OPLAT_SAMPLERS[:], spans = {qsp}}
		for fma in ([2]bool{false, true}) {
			jit_destroy(&m.program)
			jit_compile(&m.program, fma)
			run_f32(&m.program, mem.ptr_to_bytes(&fpush), W, H, out_jit, temp_scratch(), opts)
			run_f32_interp(&m.program, mem.ptr_to_bytes(&fpush), W, H, out_vm, temp_scratch(), opts)
			a, b := slice.reinterpret([]u32, out_jit), slice.reinterpret([]u32, out_vm)
			for i in 0 ..< len(a) {
				if a[i] != b[i] {
					testing.expectf(t, false, "%s (fma=%v mode=%d) word %d (px %d coords %v): jit %08x != vm %08x", label, fma, mode, i, i / 4, q[i / 4], a[i], b[i], loc = loc)
					return false
				}
			}
		}
		return true
	}

	seed := u32(0x13572468)
	wraps4 := [4][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Clamp}, {.Clamp, .Repeat}, {.Repeat, .Repeat}}
	wraps2 := [2][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Repeat}}

	// 1. Rgba8 route 2: small/odd sizes + padded stride across all 4 wraps.
	for sz in ([6][2]int{{1, 1}, {1, 5}, {5, 1}, {2, 2}, {7, 5}, {16, 16}}) {
		pad := 3 if sz.x >= 7 else 0
		for w in wraps4 {
			im, _ := make_img(.Rgba8, 4, sz.x, sz.y, 1, 1, pad, 0, w, &seed)
			if !cmp_case(t, mods[0], im, queries, out_jit, out_vm, 0, fmt.tprintf("rgba8_%dx%d_%v", sz.x, sz.y, w)) {
				return
			}
		}
	}

	// 2. Partial component masks & masked lanes (mode=1) on Rgba8 7x5 padded route 2.
	for mi in 1 ..< len(mods) {
		for w in wraps4 {
			im, _ := make_img(.Rgba8, 4, 7, 5, 1, 1, 3, 0, w, &seed)
			if !cmp_case(t, mods[mi], im, queries, out_jit, out_vm, 0, fmt.tprintf("rgba8_mask_%s_%v", masks[mi].name, w)) {
				return
			}
		}
	}
	for w in wraps4 {
		im, _ := make_img(.Rgba8, 4, 7, 5, 1, 1, 3, 0, w, &seed)
		if !cmp_case(t, mods[0], im, queries, out_jit, out_vm, 1, fmt.tprintf("rgba8_pred_%v", w)) {
			return
		}
	}

	// 3. Rgba8 general path: 16x16 full mip chain (full + partial mask), and 2D array (1 & 3 mips).
	for w in wraps4 {
		im, _ := make_img(.Rgba8, 4, 16, 16, 5, 1, 3, 0, w, &seed)
		if !cmp_case(t, mods[0], im, queries, out_jit, out_vm, 0, fmt.tprintf("rgba8_mips_%v", w)) {
			return
		}
	}
	for w in wraps2 {
		im_ga, _ := make_img(.Rgba8, 4, 16, 16, 5, 1, 3, 0, w, &seed)
		if !cmp_case(t, mods[2], im_ga, queries, out_jit, out_vm, 0, fmt.tprintf("rgba8_mips_ga_%v", w)) {
			return
		}
		for nlev in ([2]int{1, 3}) {
			im_arr, _ := make_img(.Rgba8, 4, 16, 16, nlev, 3, 2, 0, w, &seed)
			if !cmp_case(t, arr_m, im_arr, queries, out_jit, out_vm, 0, fmt.tprintf("rgba8_arr_lev%d_%v", nlev, w)) {
				return
			}
		}
	}

	// 4. Size boundary 32768 (route 2 / f32 FMA) vs 32769 (route 0 / f64 fallback) on Rgba8 & Gray8.
	for f in ([2]Channel_Format{.Rgba8, .Gray8}) {
		comps := 4 if f == .Rgba8 else 1
		for sz in ([4][2]int{{32768, 2}, {2, 32768}, {32769, 2}, {2, 32769}}) {
			for w in wraps2 {
				im, backing := make_img(f, comps, sz.x, sz.y, 1, 1, 1, 1 if f == .Gray8 else 0, w, &seed, context.allocator)
				ok_c := cmp_case(t, mods[0], im, queries, out_jit, out_vm, 0, fmt.tprintf("%v_%dx%d_%v", f, sz.x, sz.y, w))
				delete(backing, context.allocator)
				if !ok_c {
					return
				}
			}
		}
	}

	// 5. Non-Rgba8 formats (route != Rgba8 + general f32 FMA / f64 axes, padded & misaligned).
	for w in wraps4 {
		for mis in ([2]int{1, 3}) {
			im_g8, _ := make_img(.Gray8, 1, 7, 5, 1, 1, 2, mis, w, &seed)
			if !cmp_case(t, mods[0], im_g8, queries, out_jit, out_vm, 0, fmt.tprintf("gray8_mis%d_%v", mis, w)) {
				return
			}
		}
	}
	for w in wraps2 {
		im_g16, _ := make_img(.Gray16, 1, 7, 5, 1, 1, 2, 2, w, &seed)
		if !cmp_case(t, mods[0], im_g16, queries, out_jit, out_vm, 0, fmt.tprintf("gray16_%v", w)) {
			return
		}
		im_f16, _ := make_img(.Rgba16f, 4, 7, 5, 1, 1, 1, 0, w, &seed)
		if !cmp_case(t, mods[0], im_f16, queries, out_jit, out_vm, 0, fmt.tprintf("rgba16f_%v", w)) {
			return
		}
		for comps in ([3]int{1, 2, 4}) {
			im_f32, _ := make_img(.F32, comps, 7, 5, 1, 1, 2, 0, w, &seed)
			if !cmp_case(t, mods[0], im_f32, queries, out_jit, out_vm, 0, fmt.tprintf("f32x%d_%v", comps, w)) {
				return
			}
		}
	}
}

// A signaling NaN coordinate reads what a quiet one does (the rule: any
// NaN is index -2^31), on every bound path, in both engines. v0.0.22's
// interpreter clamped one to 1 for F32 Linear images on arm64 at
// -o:speed (its clamp compiled to fmaxnm and fminnm), reading the last
// texel where x86 and the quiet NaN read the first.
@(test)
test_bound_channel_signaling_nan :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
push P {
    readonly vec4* q;
    texture2D s;
    sampler smp;
} p;
layout(location = 0) out vec4 o;
void main() {
    vec4 c = p.q[int(gl_FragCoord.x)];
    o = textureLod(p.s, p.smp, c.xy, c.z);
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	Nan_Push :: struct { q: u64, s: u32, smp: u32 }
	// Quiet first, then signaling ones of both signs, at lod 0 and 0.3.
	NANS :: [5]u32{0x7fc00000, 0x7f800001, 0xff800001, 0x7fbfffff, 0xffc00001}
	for format in ([2]Channel_Format{.F32, .Rgba8}) {
		for filter in Channel_Filter {
			for wrap in ([2]Channel_Wrap{.Clamp, .Repeat}) {
				for mips in ([2]bool{false, true}) {
					for n in ([3]int{3, 37, 1000}) {
						im := make_test_image(format, 1 if format == .F32 else 4, n, 5, mips, u32(n))
						im.filter, im.wrap = filter, {wrap, wrap}
						for ax in 0 ..< 2 {
							q: [10][4]f32
							nans := NANS
							for &e, i in q {
								a := transmute(f32)nans[i % 5]
								lod := f32(0.3) if i >= 5 else 0
								e = {a, 0.43, lod, 0} if ax == 0 else {0.43, a, lod, 0}
							}
							qp, qsp := span_of(q[:])
							npush := Nan_Push{q = qp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
							for jit in ([2]bool{true, false}) {
								out := make([][4]f32, 10, context.temp_allocator)
								opts := Run_Options{textures = {im}, samplers = OPLAT_SAMPLERS[:], spans = {qsp}}
								if jit {
									run_f32(&m.program, mem.ptr_to_bytes(&npush), 10, 1, out, temp_scratch(), opts)
								} else {
									run_f32_interp(&m.program, mem.ptr_to_bytes(&npush), 10, 1, out, temp_scratch(), opts)
								}
								for i in 0 ..< 10 {
									ref := out[i / 5 * 5]
									testing.expectf(t, transmute([4]u32)out[i] == transmute([4]u32)ref, "%v %v %v mips=%v n=%d axis %d jit=%v coord %08x: %v, a quiet NaN reads %v", format, filter, wrap, mips, n, ax, jit, nans[i % 5], out[i], ref)
								}
							}
						}
					}
				}
			}
		}
	}
}

// Coordinates whose f32 product with the size rounds to a whole number
// (u just below k / n): the texel is floor of the exact product, k - 1.
@(test)
test_bound_channel_floor_ties :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
push P {
    readonly vec4* q;
    texture2D s;
    sampler smp;
} p;
layout(location = 0) out vec4 o;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 c = p.q[px.y * 16 + px.x];
    o = textureLod(p.s, p.smp, c.xy, 0.0) + textureLod(p.s, p.smp, c.zw, 0.0) * 1000.0;
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	Floor_Push :: struct { q: u64, s: u32, smp: u32 }
	// With FMA (where the CPU has it) and without: the JIT's two exact
	// floors.
	for fma in ([2]bool{true, false}) {
	jit_destroy(&m.program)
	jit_compile(&m.program, fma)
	for n in ([5]int{3, 7, 13, 49, 1003}) {
		// F32 Nearest: the stubs' inline floor; Rgba8 Nearest: sample_sub's.
		for format in ([2]Channel_Format{.F32, .Rgba8}) {
		for filter in Channel_Filter {
			im := make_test_image(format, 1 if format == .F32 else 4, n, n, false, 2)
			im.filter = filter
			q: [256][4]f32
			for &e, i in q {
				k := 1 + (i * 7) % (n - 1)
				// u at, just below and just above k / n, and the same for v.
				u := f32(k) / f32(n)
				bits := transmute(u32)u
				e = {transmute(f32)(bits - u32(i % 3)), transmute(f32)(bits + u32(i % 2)), transmute(f32)(bits - 1), transmute(f32)(bits - 2)}
			}
			qp, qsp := span_of(q[:])
			flpush := Floor_Push{q = qp, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
			outs: [2][][4]f32
			for &o in outs {
				o = make([][4]f32, 16 * 16, context.temp_allocator)
			}
			flopts := Run_Options{textures = {im}, samplers = OPLAT_SAMPLERS[:], spans = {qsp}}
			run_f32(&m.program, mem.ptr_to_bytes(&flpush), 16, 16, outs[0], temp_scratch(), flopts)
			run_f32_interp(&m.program, mem.ptr_to_bytes(&flpush), 16, 16, outs[1], temp_scratch(), flopts)
			a, b := slice.reinterpret([]u32, outs[0]), slice.reinterpret([]u32, outs[1])
			for i in 0 ..< len(a) {
				if a[i] != b[i] {
					testing.expectf(t, false, "fma %v n %d %v %v word %d: jit %08x vm %08x", fma, n, format, filter, i, a[i], b[i])
					break
				}
			}
			for e, pix in q {
				want := canon_v4(ref_bound_sample(&im, e.x, e.y, 0) + ref_bound_sample(&im, e.z, e.w, 0) * 1000.0)
				if transmute([4]u32)outs[1][pix] != transmute([4]u32)want {
					testing.expectf(t, false, "fma %v n %d %v %v pix %d: vm %v rule %v", fma, n, format, filter, pix, outs[1][pix], want)
					break
				}
			}
		}
		}
	}
	}
}

@(test)
test_bound_channel_mixing_and_runners :: proc(t: ^testing.T) {
	r_img := [4]f32{0.5, -1.25, 2.0, 0.75}
	rg_img := [4][2]f32{{0.25, 0.5}, {1.25, -0.5}, {-0.75, 1.5}, {2.25, 0.125}}
	rgba_img := [4][4]f32{
		{0.125, 0.25, 0.5, 0.75},
		{1.5, -0.25, 0.75, 0.5},
		{-0.5, 1.25, -0.75, 0.25},
		{2.0, 0.5, 1.0, 1.25},
	}

	// 1. Mixed bound (ch 0 Nearest r32f, ch 2 Linear rg32f) and unbound (ch 1 empty Channel_Image, ch 3 past slice),
	// keeping >8 live vec4 values across the unbound calls to stress BB register cache flush/restore,
	// plus cross-BB unbound texelFetch with dynamic lod.
	mix_src := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform sampler2D s2;
uniform sampler2D s3;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec2 uv = vec2((float(px.x & 1) + 0.5) * 0.5, (float(px.y & 1) + 0.5) * 0.5);
    vec4 v0 = vec4(float(px.x) + 1.0, 2.0, 3.0, 4.0);
    vec4 v1 = v0 * 1.5 + vec4(0.25);
    vec4 v2 = v1 - vec4(0.5, 0.25, 0.125, 0.0);
    vec4 b0 = textureLod(s0, uv, 0.0);
    vec4 u1 = textureLod(s1, uv, 2.0);
    vec4 f1 = texelFetch(s1, px & 1, px.y & 1);
    vec4 f2 = texelFetch(s1, px & 1, (px.x & 1) == 0 ? 1 : 3);
    vec4 b2 = textureLod(s2, vec2(0.5, 0.5), 0.0);
    vec4 u3 = textureLod(s3, uv, 1.0);
    o0 = (v0 + v1 + v2) * 0.01 + b0 + u1 + f1 + f2;
    o1 = b2 + u3;
}`
	mm, merrs, mok := compile(mix_src, {profile = .Glsl, stage = .Fragment})
	defer destroy(mm)
	testing.expectf(t, mok, "mix compile failed:\n%s", format_errors(merrs, context.temp_allocator))
	if !mok {
		return
	}

	mblock := alloc_block(max(mm.block_size, 16))
	mcimgs := [3]Channel_Image {
		channel_image(r_img[:], 2, 2, .Nearest),
		{data = r_img[:0], width = 2, height = 2, components = 1}, // non-nil empty slice -> unbound ch 1
		channel_image(rg_img[:], 2, 2, .Linear),
		// ch 3 past slice length -> also unbound
	}

	// Test `run_targets` (JIT vs Interpreter) with mixed bound and unbound channels.
	tj0, tj1 := make([][4]f32, 16, context.temp_allocator), make([][4]f32, 16, context.temp_allocator)
	tv0, tv1 := make([][4]f32, 16, context.temp_allocator), make([][4]f32, 16, context.temp_allocator)

	run_targets_fixed(mm, mblock, 4, 4, {tj0, tj1}, mcimgs[:])
	run_targets_interp_fixed(mm, mblock, 4, 4, {tv0, tv1}, mcimgs[:])
	testing.expect(t, slice.equal(slice.reinterpret([]u32, tj0), slice.reinterpret([]u32, tv0)))
	testing.expect(t, slice.equal(slice.reinterpret([]u32, tj1), slice.reinterpret([]u32, tv1)))

	// Test `run` (RGBA8) and extra entries > SAMPLER_COUNT in textures.
	long_cimgs: [SAMPLER_COUNT + 2]Channel_Image
	long_cimgs[0] = mcimgs[0]
	long_cimgs[2] = mcimgs[2]
	long_cimgs[SAMPLER_COUNT] = channel_image(r_img[:], 2, 2, .Nearest)
	u8_jit := make([]u8, 4 * 4 * 4, context.temp_allocator)
	u8_vm := make([]u8, 4 * 4 * 4, context.temp_allocator)
	run_fixed(mm, mblock, 4, 4, u8_jit, 16, long_cimgs[:])
	{
		sb, si := mm.program.jit_body, mm.program.jit_init
		mm.program.jit_body, mm.program.jit_init = nil, nil
		run_fixed(mm, mblock, 4, 4, u8_vm, 16, long_cimgs[:])
		mm.program.jit_body, mm.program.jit_init = sb, si
	}
	testing.expect(t, slice.equal(u8_jit, u8_vm))

	// Test `run_fragment` with Fragment_Quads (odd count = 3 + helper lanes).
	origin := [3][2]i32{{0, 0}, {2, 0}, {0, 2}}
	helpers := [3]Quad_Lanes{{}, {3}, {1, 2}}
	fq := Fragment_Quads{count = 3, origin = origin[:], helpers = helpers[:]}
	fj0, fj1 := make([][4]f32, 12, context.temp_allocator), make([][4]f32, 12, context.temp_allocator)
	fv0, fv1 := make([][4]f32, 12, context.temp_allocator), make([][4]f32, 12, context.temp_allocator)
	sh_j, sh_v := make([]Quad_Lanes, 3, context.temp_allocator), make([]Quad_Lanes, 3, context.temp_allocator)
	run_fragment_fixed(mm, mblock, fq, {fj0, fj1}, sh_j, temp_scratch(), long_cimgs[:])
	{
		sb, si := mm.program.jit_body, mm.program.jit_init
		mm.program.jit_body, mm.program.jit_init = nil, nil
		run_fragment_fixed(mm, mblock, fq, {fv0, fv1}, sh_v, temp_scratch(), long_cimgs[:])
		mm.program.jit_body, mm.program.jit_init = sb, si
	}
	testing.expect(t, slice.equal(sh_j, sh_v))
	testing.expect(t, slice.equal(slice.reinterpret([]u32, fj0), slice.reinterpret([]u32, fv0)))
	testing.expect(t, slice.equal(slice.reinterpret([]u32, fj1), slice.reinterpret([]u32, fv1)))

	// Straight-line unbound texelFetch shaders so uv (`b`) and lod (`c`) each live strictly in the BB cache.
	for uf_src in ([?]string{
		"#version 310 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { ivec2 p = ivec2(gl_FragCoord.xy); o = texelFetch(s, p & 1, 0); }",
		"#version 310 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(1, 0), int(gl_FragCoord.x)); }",
	}) {
		uf_m, _, uf_ok := compile(uf_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(uf_m)
		testing.expect(t, uf_ok)
		if uf_ok {
			uf_j := make([][4]f32, 4, context.temp_allocator)
			uf_v := make([][4]f32, 4, context.temp_allocator)
			run_f32_fixed(uf_m, nil, 2, 2, uf_j)
			run_f32_interp_fixed(uf_m, nil, 2, 2, uf_v)
			testing.expect(t, slice.equal(slice.reinterpret([]u32, uf_j), slice.reinterpret([]u32, uf_v)))
		}
	}

	// 2. Unbound `sampler2DArray` alongside a bound `sampler2D` in one shader succeeds.
	arr_mix_src := `#version 310 es
precision highp float;
uniform sampler2D s2d;
uniform sampler2DArray sArr;
layout(location = 0) out vec4 o;
void main() {
    o = textureLod(s2d, vec2(0.25, 0.25), 0.0) + textureLod(sArr, vec3(0.5, 0.5, 1.0), 0.0);
}`
	am, aerrs, aok := compile(arr_mix_src, {profile = .Glsl, stage = .Fragment})
	defer destroy(am)
	testing.expectf(t, aok, "arr mix failed:\n%s", format_errors(aerrs, context.temp_allocator))
	if aok {
		aj := make([][4]f32, 4, context.temp_allocator)
		av := make([][4]f32, 4, context.temp_allocator)
		acimgs := [2]Channel_Image{channel_image(r_img[:], 2, 2, .Nearest), {}}
		run_f32_fixed(am, nil, 2, 2, aj, acimgs[:])
		run_f32_interp_fixed(am, nil, 2, 2, av, acimgs[:])
		testing.expect(t, slice.equal(slice.reinterpret([]u32, aj), slice.reinterpret([]u32, av)))
	}

	// 3. `run_vertex` (11 vertices, first_vertex = 2) with bound Nearest & Linear channels.
	vs_src := `#version 310 es
uniform sampler2D s0;
uniform sampler2D s1;
out vec4 vData;
void main() {
    int id = gl_VertexID;
    vec2 uv = vec2(float(id & 1) * 0.5 + 0.25, float((id >> 1) & 1) * 0.5 + 0.25);
    vec4 a = textureLod(s0, uv, 0.0);
    vec4 b = textureLod(s1, vec2(0.5, 0.5), 0.0);
    vec4 f = texelFetch(s0, ivec2(id % 3, 0), 0);
    ivec2 sz = textureSize(s1, 0);
    gl_Position = a + b;
    vData = f + vec4(vec2(sz), 0.0, 0.0);
}`
	vm, verrs, vok := compile(vs_src, {profile = .Glsl, stage = .Vertex})
	defer destroy(vm)
	testing.expectf(t, vok, "vs compile failed:\n%s", format_errors(verrs, context.temp_allocator))
	if vok {
		VN :: 11
		pj, pv_pos := make([][4]f32, VN, context.temp_allocator), make([][4]f32, VN, context.temp_allocator)
		vj, vv := make([]f32, VN * vm.varying_floats, context.temp_allocator), make([]f32, VN * vm.varying_floats, context.temp_allocator)
		vcimgs := [2]Channel_Image{channel_image(r_img[:], 2, 2, .Nearest), channel_image(rg_img[:], 2, 2, .Linear)}
		vopts := Run_Options{first_vertex = 2}
		run_vertex_fixed(vm, nil, VN, pj, vj, temp_scratch(), vcimgs[:], vopts)
		{
			sb, si := vm.program.jit_body, vm.program.jit_init
			vm.program.jit_body, vm.program.jit_init = nil, nil
			run_vertex_fixed(vm, nil, VN, pv_pos, vv, temp_scratch(), vcimgs[:], vopts)
			vm.program.jit_body, vm.program.jit_init = sb, si
		}
		testing.expect(t, slice.equal(slice.reinterpret([]u32, pj), slice.reinterpret([]u32, pv_pos)))
		testing.expect(t, slice.equal(slice.reinterpret([]u32, vj), slice.reinterpret([]u32, vv)))
		// id == 2 -> id % 3 == 2 -> out-of-bounds on 2x2 s0 -> f == (0,0,0,0), sz == (2,2).
		testing.expect_value(t, [4]f32{vj[0], vj[1], vj[2], vj[3]}, [4]f32{2, 2, 0, 0})
	}

	// 4. `run_compute` sampling bound r32f, rg32f, rgba32f and an unbound channel.
	cs_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 2) in;
push P {
    writeonly vec4* v;
    texture2D s0;
    texture2D s1;
    texture2D s2;
    texture2D s3;
    sampler smp0;
    sampler smp1;
    sampler smp2;
    sampler smp3;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec2 uv = vec2(float(i & 1u) * 0.5 + 0.25, 0.5);
    vec4 a = textureLod(p.s0, p.smp0, uv, 0.0);
    vec4 b = textureLod(p.s1, p.smp1, vec2(0.5, 0.5), 2.0);
    vec4 c = textureGrad(p.s2, p.smp2, vec2(0.5, 0.5), vec2(0.1, 0.0), vec2(0.0, 0.1));
    vec4 f = texelFetch(p.s2, ivec2(int(i) - 1, 1), 0);
    vec4 u = textureLod(p.s3, p.smp3, uv, 1.0);
    ivec2 sz = textureSize(p.s2, 0);
    p.v[i] = a + b + c + f + u + vec4(vec2(sz), 0.0, 0.0);
}`
	cm, cerrs, cok := compile(cs_src, {profile = .Glsl, stage = .Compute})
	defer destroy(cm)
	testing.expectf(t, cok, "cs compile failed:\n%s", format_errors(cerrs, context.temp_allocator))
	if cok {
		words := make([]u32, 16 * 4, context.temp_allocator)
		wp, wsp := span_of(words)
		Mix_Cs_Push :: struct {
			v: u64,
			s0, s1, s2, s3: u32,
			smp0, smp1, smp2, smp3: u32,
		}
		texs := [3]Channel_Image{
			channel_image(r_img[:], 2, 2, .Nearest),
			channel_image(rg_img[:], 2, 2, .Linear),
			channel_image(rgba_img[:], 2, 2, .Linear),
		}
		cpush := Mix_Cs_Push{
			v = wp, s0 = 0, s1 = 1, s2 = 2, s3 = 3,
			smp0 = oplat_sampler_index(.Nearest, {.Clamp, .Clamp}),
			smp1 = oplat_sampler_index(.Linear, {.Clamp, .Clamp}),
			smp2 = oplat_sampler_index(.Linear, {.Clamp, .Clamp}),
			smp3 = 0,
		}
		copts := Run_Options {
			spans    = {wsp},
			textures = texs[:],
			samplers = OPLAT_SAMPLERS[:],
		}
		run_compute(&cm.program, mem.ptr_to_bytes(&cpush), {2, 1, 1}, temp_scratch(), copts)
		v4 := slice.reinterpret([][4]f32, words)
		// At i = 0: uv = (0.25, 0.5):
		// s0 Nearest(0.25*2=0.5->0, 0.5*2=1.0->1) -> (r_img[2], 0, 0, 1) = (2.0, 0, 0, 1)
		// s1 Linear(0.5, 0.5) -> average of all 4 rg_img texels, b=0, a=1
		// s2 Linear(0.5, 0.5) -> average of all 4 rgba_img texels
		// f = texelFetch(s2, (-1, 1), 0) -> (0, 0, 0, 0)
		// u (unbound s3) -> (0, 0, 0, 0)
		avg_rg := (rg_img[0] + rg_img[1] + rg_img[2] + rg_img[3]) * 0.25
		avg_rgba := (rgba_img[0] + rgba_img[1] + rgba_img[2] + rgba_img[3]) * 0.25
		want0 := [4]f32{2.0, 0, 0, 1} + [4]f32{avg_rg.x, avg_rg.y, 0, 1} + avg_rgba + [4]f32{2, 2, 0, 0}
		for k in 0 ..< 4 {
			testing.expectf(t, abs(v4[0][k] - want0[k]) <= 1e-6, "compute lane 0[%d]: got %v, want %v", k, v4[0][k], want0[k])
		}
	}

	// 5. multipass Pass_Graph: Buffer A renders float values, Image pass samples Buffer A as a bound Linear Channel_Image.
	{
		g, gerrs, gok := compile_program({
			sources = #partial {
				.Buffer_A = "void mainImage(out vec4 c, in vec2 fc) { c = vec4(fc.x, -fc.y, 2.5, 0.5); }",
				.Image    = "void mainImage(out vec4 c, in vec2 fc) { c = texture(iChannel0, fc / iResolution.xy); }",
			},
			channels = #partial {.Image = {0 = {.Buffer, u8(Pass_Kind.Buffer_A)}}},
		})
		defer destroy_program(g)
		testing.expectf(t, gok, "pass graph failed:\n%s", format_errors(gerrs, context.temp_allocator))
		if gok {
			GW, GH :: 6, 4
			buf_a := make([][4]f32, GW * GH, context.temp_allocator)
			blk_a := alloc_block(g.passes[0].module.block_size)
			write_builtins(blk_a, {resolution = {GW, GH, 1}})
			run_f32_fixed(g.passes[0].module, blk_a, GW, GH, buf_a)

			blk_i := alloc_block(g.passes[1].module.block_size)
			write_builtins(blk_i, {resolution = {GW, GH, 1}})
			img_j := make([][4]f32, GW * GH, context.temp_allocator)
			img_v := make([][4]f32, GW * GH, context.temp_allocator)
			itexs := [1]Channel_Image{channel_image(buf_a, GW, GH, .Linear)}
			run_f32_fixed(g.passes[1].module, blk_i, GW, GH, img_j, itexs[:])
			run_f32_interp_fixed(g.passes[1].module, blk_i, GW, GH, img_v, itexs[:])
			testing.expect(t, slice.equal(slice.reinterpret([]u32, img_j), slice.reinterpret([]u32, img_v)))
			testing.expect_value(t, img_j[0], [4]f32{0.5 / 1.0, 0, 1, 1})
		}
	}

	// 6. testdata/bound_channels.frag compiles, passes spirv-val, and matches bit-for-bit between JIT and Interpreter.
	{
		bc_bytes, rerr := os.read_entire_file("testdata/bound_channels.frag", context.temp_allocator)
		testing.expect(t, rerr == nil)
		if rerr == nil {
			bcm, bcerrs, bcok := compile(string(bc_bytes), {profile = .Glsl, stage = .Fragment})
			defer destroy(bcm)
			testing.expectf(t, bcok, "bound_channels.frag failed:\n%s", format_errors(bcerrs, context.temp_allocator))
			if bcok {
				if have_spirv_val() {
					expect_valid_spirv(t, "bound_channels.frag", bcm.spirv)
				}
				bc_cimgs := [6]Channel_Image {
					channel_image(r_img[:], 2, 2, .Nearest),
					channel_image(rg_img[:], 2, 2, .Nearest),
					channel_image(rgba_img[:], 2, 2, .Nearest),
					channel_image(r_img[:], 2, 2, .Linear),
					channel_image(rg_img[:], 2, 2, .Linear),
					channel_image(rgba_img[:], 2, 2, .Linear),
				}
				bc_j := make([][4]f32, 64 * 36, context.temp_allocator)
				bc_v := make([][4]f32, 64 * 36, context.temp_allocator)
				run_f32_fixed(bcm, nil, 64, 36, bc_j, bc_cimgs[:])
				run_f32_interp_fixed(bcm, nil, 64, 36, bc_v, bc_cimgs[:])
				testing.expect(t, slice.equal(slice.reinterpret([]u32, bc_j), slice.reinterpret([]u32, bc_v)))
			}
		}
	}
}

@(private = "file")
compile_simple_frag_for_ensure :: proc(t: ^testing.T, src := "#version 310 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec2(0.5), 0.0); }") -> ^Module {
	m, _, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	testing.cleanup(t, proc(p: rawptr) { destroy((^Module)(p)) }, m)
	testing.expect(t, ok)
	return m
}

@(test)
test_channel_image_ensure_array :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [2]f32{1, 2}
	im := channel_image(px[:], 1, 1)
	im.layers = 2
	testing.expect_assert_message(t, "oksl: a Channel_Image with layers binds to a sampler2DArray channel")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

@(test)
test_channel_image_ensure_comps_zero :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]f32{1, 2, 3, 4}
	testing.expect_assert_message(t, "oksl: Channel_Image.components must be 1, 2 or 4")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 1, height = 1, components = 0}})
}

@(test)
test_channel_image_ensure_comps_three :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [4]f32{1, 2, 3, 4}
	testing.expect_assert_message(t, "oksl: Channel_Image.components must be 1, 2 or 4")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 1, height = 1, components = 3}})
}

@(test)
test_channel_image_ensure_filter :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	texs := [1]Channel_Image{{data = px[:], width = 1, height = 1, components = 1}}
	smps := [1]Gpu_Sampler{{filter = Channel_Filter(5), wrap = {.Clamp, .Clamp}}}
	push := [4]u32{0, 0, 0, 0}
	testing.expect_assert_message(t, "oksl: invalid Channel_Image.filter")
	run_f32(&m.program, slice.to_bytes(push[:]), 0, 0, nil, temp_scratch(), {textures = texs[:], samplers = smps[:]})
}

@(test)
test_channel_image_ensure_width :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 0, height = 1, components = 1}})
}

@(test)
test_channel_image_ensure_height :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 1, height = 0, components = 1}})
}

@(test)
test_channel_image_ensure_px_overflow :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 1 << 32, height = 1 << 32, components = 1}})
}

@(test)
test_channel_image_ensure_need_overflow :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 1 << 31, height = 1 << 31, components = 4}})
}

@(test)
test_channel_image_ensure_max_i32 :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 65536, height = 32768, components = 1}})
}

// An F32 row of 2^31 bytes fits the 31-bit float index but not a row.
@(test)
test_channel_image_ensure_f32_row :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image dimensions out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {{format = .F32, data = px[:], components = 1, width = 1 << 29, height = 1}})
}

@(test)
test_channel_image_ensure_short :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [23]f32{}
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_f32_fixed(m, nil, 0, 0, nil, {{data = px[:], width = 4, height = 3, components = 2}})
}

@(test)
test_channel_image_ensure_vertex :: proc(t: ^testing.T) {
	m, _, ok := compile("#version 310 es\nuniform sampler2D s;\nvoid main() { gl_Position = textureLod(s, vec2(0.0), 0.0); }", {profile = .Glsl, stage = .Vertex})
	testing.cleanup(t, proc(p: rawptr) { destroy((^Module)(p)) }, m)
	testing.expect(t, ok)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_vertex_fixed(m, nil, 0, nil, nil, temp_scratch(), {{data = px[:], width = 2, height = 2, components = 1}})
}

@(test)
test_channel_image_ensure_fragment :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_fragment_fixed(m, nil, {}, nil, nil, temp_scratch(), {{data = px[:], width = 2, height = 2, components = 1}})
}

@(test)
test_channel_image_ensure_compute :: proc(t: ^testing.T) {
	m, _, ok := compile("#version 310 es\nlayout(local_size_x = 1) in;\nuniform sampler2D s;\nvoid main() { vec4 v = textureLod(s, vec2(0.0), 0.0); }", {profile = .Glsl, stage = .Compute})
	testing.cleanup(t, proc(p: rawptr) { destroy((^Module)(p)) }, m)
	testing.expect(t, ok)
	px := [1]f32{1}
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	fp: Fixed_Push
	push, ro := fixed_push(&fp, m, nil, {{data = px[:], width = 2, height = 2, components = 1}})
	run_compute(&m.program, push, {0, 1, 1}, temp_scratch(), ro)
}

@(test)
test_texel_fetch_taps_and_eval :: proc(t: ^testing.T) {
	// 1. Vertex shader with texelFetch helper called twice, and side-effecting p and lod.
	{
		VS :: `#version 310 es
uniform sampler2D map;
vec4 fetch(int i) {
    return texelFetch(map, ivec2(i, 0), 0);
}
void main() {
    int idx_p = 0;
    int idx_l = 0;
    float a = fetch(1).x;
    float b = fetch(3).x;
    float c = texelFetch(map, ivec2(idx_p++, 0), idx_l++).x;
    gl_Position = vec4(a + float(gl_VertexID), b, float(idx_p * 100 + idx_l * 1000) + c, 1.0);
}`
		m, errs, ok := compile(VS, {profile = .Glsl, stage = .Vertex})
		defer destroy(m)
		if testing.expectf(t, ok, "vs compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
			if have_spirv_val() {
				expect_valid_spirv(t, "vs_texel_fetch", m.spirv)
			}
			testing.expect_value(t, strings.count(m.msl, "idx_p++"), 1)
			testing.expect_value(t, strings.count(m.msl, "idx_l++"), 1)
			testing.expect(t, strings.contains(m.msl, ".get_width(") && !strings.contains(m.msl, "float2(1.0f, -1.0f)"))

			tex := [4]f32{10, 20, 30, 40}
			texs := [1]Channel_Image{channel_image(tex[:], 4, 1, .Nearest)}
			for interp in ([2]bool{false, true}) {
				sb, si := m.program.jit_body, m.program.jit_init
				if interp {
					m.program.jit_body, m.program.jit_init = nil, nil
				}
				gp: [1][4]f32
				run_vertex_fixed(m, nil, 1, gp[:], nil, temp_scratch(), texs[:])
				m.program.jit_body, m.program.jit_init = sb, si
				testing.expectf(t, gp[0] == {20.0, 40.0, 1110.0, 1.0}, "interp=%v gl_Position=%v", interp, gp[0])
			}
		}
	}

	// 2. Buffer-backed p and lod (trim_buffer_loads), unsigned vs signed lod, mip size,
	//    masked quads/lanes, channel 15, and ternary short-circuiting (can_select_expr).
	{
		FS_BUF :: `#version 310 es
precision highp float;
push P {
    readonly ivec4* b;
    readonly uvec4* ub;
    texture2D s;
} p;
out vec4 o;
void main() {
    vec4 skip = false ? texelFetch(p.s, ivec2(0), 0) : vec4(7.0);
    if (gl_FragCoord.x < 2.0 && gl_FragCoord.y < 2.0) {
        vec4 u = texelFetch(p.s, p.b[0].xy, p.ub[0].x);
        vec4 sgn = texelFetch(p.s, p.b[0].xy, p.b[1].x);
        o = u + sgn + skip;
    } else {
        o = skip;
    }
}`
		fm, ferrs, fok := compile(FS_BUF, {profile = .Glsl, stage = .Fragment})
		defer destroy(fm)
		if testing.expectf(t, fok, "fs_buf failed:\n%s", format_errors(ferrs, context.temp_allocator)) {
			if have_spirv_val() {
				expect_valid_spirv(t, "fs_buf_texel_fetch", fm.spirv)
			}
			// p.b[0].xy = (1, 1), p.ub[0].x = 1u, p.b[1].x = 0: texel (1, 1) of
			// the 4x2 level 1 and of the 8x4 level 0.
			im := make_test_image(.F32, 4, 8, 4, true, 3)
			b_words := [8]u32{1, 1, 99, 99, 0, 99, 99, 99}
			u_words := [4]u32{1, 99, 99, 99}
			bp, bsp := span_of(b_words[:])
			up, usp := span_of(u_words[:])
			Fs_Push :: struct { b, ub: u64, s: u32 }
			fpush := Fs_Push{b = bp, ub = up, s = 0}
			for interp in ([2]bool{false, true}) {
				run_rec :: proc(fm: ^Module, fpush: ^Fs_Push, interp: bool, w, h: int, out: [][4]f32, opts: Run_Options) {
					if interp {
						run_f32_interp(&fm.program, mem.ptr_to_bytes(fpush), w, h, out, temp_scratch(), opts)
					} else {
						run_f32(&fm.program, mem.ptr_to_bytes(fpush), w, h, out, temp_scratch(), opts)
					}
				}
				out := make([][4]f32, 4 * 4, context.temp_allocator)
				run_rec(fm, &fpush, interp, 4, 4, out, {textures = {im}, spans = {bsp, usp}})
				want1 := ref_bound_fetch_texel(&im, 1, 1, 1)
				want0 := ref_bound_fetch_texel(&im, 1, 1, 0)
				testing.expect_value(t, out[0], want1 + want0 + [4]f32{7, 7, 7, 7})
				testing.expect_value(t, out[2], [4]f32{7, 7, 7, 7})

				// Unbound texture writes 0 on fetched lanes.
				out_nil := make([][4]f32, 4, context.temp_allocator)
				run_rec(fm, &fpush, interp, 2, 1, out_nil, {spans = {bsp, usp}})
				testing.expect_value(t, out_nil[0], [4]f32{7, 7, 7, 7})

				// Out of range reads 0: uint lod 2^32 - 1 and int -1, 4, 2^31 past the
				// 8x4 chain's 4 levels; texel (1, 2) at 4x2 level 1, (1, 0) at 1x1 level 3,
				// texel (8, 0) and (-1, 0) at level 0.
				Range_Case :: struct { x, y, lod: u32 }
				cases := [?]Range_Case {
					{1, 1, 0xffffffff}, {1, 1, 4}, {1, 1, 1 << 31}, {1, 2, 1},
					{1, 0, 3}, {8, 0, 0}, {0xffffffff, 0, 0},
				}
				for c in cases {
					rb := [8]u32{c.x, c.y, 0, 0, c.lod, 0, 0, 0}
					ru := [4]u32{c.lod, 0, 0, 0}
					rbp, rbsp := span_of(rb[:])
					rup, rusp := span_of(ru[:])
					rpush := Fs_Push{b = rbp, ub = rup, s = 0}
					out_r := make([][4]f32, 1, context.temp_allocator)
					run_rec(fm, &rpush, interp, 1, 1, out_r, {textures = {im}, spans = {rbsp, rusp}})
					testing.expectf(t, out_r[0] == {7, 7, 7, 7}, "interp=%v %v: %v", interp, c, out_r[0])
				}

				// In range at each level of the 8x4 chain (8x4, 4x2, 2x1, 1x1).
				for l in u32(0) ..< 4 {
					lw, lh := max(u32(8) >> l, 1), max(u32(4) >> l, 1)
					rb := [8]u32{lw - 1, lh - 1, 0, 0, l, 0, 0, 0}
					ru := [4]u32{l, 0, 0, 0}
					rbp, rbsp := span_of(rb[:])
					rup, rusp := span_of(ru[:])
					rpush := Fs_Push{b = rbp, ub = rup, s = 0}
					out_i := make([][4]f32, 1, context.temp_allocator)
					run_rec(fm, &rpush, interp, 1, 1, out_i, {textures = {im}, spans = {rbsp, rusp}})
					w_in := ref_bound_fetch_texel(&im, int(lw) - 1, int(lh) - 1, int(l))
					testing.expectf(t, out_i[0] == w_in + w_in + [4]f32{7, 7, 7, 7}, "interp=%v level %d: %v", interp, l, out_i[0])
				}
			}
		}

		// Compute texelFetch with masked lanes and unsigned/signed lod.
		CS_BUF :: `#version 310 es
layout(local_size_x = 8) in;
push P {
    readonly ivec4* b;
    readonly uvec4* ub;
    writeonly vec4* out_v;
    texture2D s;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 3u) {
        p.out_v[i] = texelFetch(p.s, p.b[0].xy, p.ub[0].x) + texelFetch(p.s, p.b[0].xy, p.b[1].x);
    }
}`
		cm, cerrs, cok := compile(CS_BUF, {profile = .Glsl, stage = .Compute})
		defer destroy(cm)
		if testing.expectf(t, cok, "cs_buf failed:\n%s", format_errors(cerrs, context.temp_allocator)) {
			// Texel (1, 2) at the uint lod 0, and at the int lod -1, out of range.
			im := make_test_image(.F32, 4, 8, 4, false, 7)
			b_words := [8]u32{1, 2, 0, 0, transmute(u32)i32(-1), 0, 0, 0}
			u_words := [4]u32{0, 0, 0, 0}
			out_w := make([]u32, 8 * 4, context.temp_allocator)
			bp, bsp := span_of(b_words[:])
			up, usp := span_of(u_words[:])
			op, osp := span_of(out_w)
			Cs_Push :: struct { b, ub, out_v: u64, s: u32 }
			cpush := Cs_Push{b = bp, ub = up, out_v = op, s = 0}
			want := ref_bound_fetch_texel(&im, 1, 2, 0)
			for interp in ([2]bool{false, true}) {
				opts := Run_Options{textures = {im}, spans = {bsp, usp, osp}}
				if interp {
					cjit_interp(&cm.program, mem.ptr_to_bytes(&cpush), {1, 1, 1}, opts)
				} else {
					run_compute(&cm.program, mem.ptr_to_bytes(&cpush), {1, 1, 1}, temp_scratch(), opts)
				}
				for i in 0 ..< 8 {
					v := slice.reinterpret([]f32, out_w[i * 4:][:4])
					w_lane := want if i < 3 else {}
					testing.expectf(t, v[0] == w_lane[0] && v[1] == w_lane[1] && v[2] == w_lane[2] && v[3] == w_lane[3], "interp=%v lane %d: %v", interp, i, v)
				}
				slice.zero(out_w)
			}
		}

		// Channel 14 (fixed-rule 15-channel 128-byte push boundary check).
		CH14 :: `#version 310 es
precision highp float;
uniform sampler2D s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14;
out vec4 o;
void main() {
    o = texelFetch(s0, ivec2(0), 0) + texelFetch(s1, ivec2(0), 0) + texelFetch(s2, ivec2(0), 0) + texelFetch(s3, ivec2(0), 0) +
        texelFetch(s4, ivec2(0), 0) + texelFetch(s5, ivec2(0), 0) + texelFetch(s6, ivec2(0), 0) + texelFetch(s7, ivec2(0), 0) +
        texelFetch(s8, ivec2(0), 0) + texelFetch(s9, ivec2(0), 0) + texelFetch(s10, ivec2(0), 0) + texelFetch(s11, ivec2(0), 0) +
        texelFetch(s12, ivec2(0), 0) + texelFetch(s13, ivec2(0), 0) + texelFetch(s14, ivec2(0), 0);
}`
		m14, e14, ok14 := compile(CH14, {profile = .Glsl, stage = .Fragment})
		defer destroy(m14)
		if testing.expectf(t, ok14, "ch14 failed:\n%s", format_errors(e14, context.temp_allocator)) {
			px := [1]f32{3.0}
			cimgs: [15]Channel_Image
			for &ci in cimgs {
				ci = channel_image(px[:], 1, 1)
			}
			out14 := make([][4]f32, 1, context.temp_allocator)
			run_f32_fixed(m14, nil, 1, 1, out14, cimgs[:])
			testing.expect_value(t, out14[0], [4]f32{45, 0, 0, 15})
		}
	}

	// 3. Shadertoy texelFetch: dynamic lod, side-effecting p and lod, flip_y from the level's height.
	{
		ST :: `void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    int idx_p = 1;
    int idx_l = int(fragCoord.x) & 1;
    vec4 t = texelFetch(iChannel0, ivec2(idx_p++, 1), idx_l++);
    fragColor = vec4(t.xy, float(idx_p) * 0.25, float(idx_l) * 0.25);
}`
		sm, serrs, sok := compile(ST, {profile = .Shadertoy, unclamped = true})
		defer destroy(sm)
		if testing.expectf(t, sok, "st texelFetch failed:\n%s", format_errors(serrs, context.temp_allocator)) {
			if have_spirv_val() {
				expect_valid_spirv(t, "st_texel_fetch", sm.spirv)
			}
			call := sm.msl[strings.index(sm.msl, "oksl_fetch_flip(tables.tex2d["):]
			testing.expect(
				t,
				!strings.contains(call[:strings.index_byte(call, '\n')], "iChannelResolution") &&
				!strings.contains(sm.msl, "float2(1.0f, -1.0f)") &&
				strings.count(sm.msl, "idx_p++") == 1 &&
				strings.count(sm.msl, "idx_l++") == 1,
			)
			blk := alloc_block(sm.block_size)
			write_builtins(blk, {resolution = {2, 1, 1}, channel_resolution = {0 = {7, 9, 1}}})

			// Bound 5x4 image: Shadertoy flip_y maps p=(1, 1) to row (4 - 1 - 1) = 2, col 1 -> index 11.
			st_img: [20]f32
			st_img[2 * 5 + 1] = 9.5
			bj := make([][4]f32, 2, context.temp_allocator)
			bv := make([][4]f32, 2, context.temp_allocator)
			st_texs := [1]Channel_Image{channel_image(st_img[:], 5, 4)}
			run_f32_fixed(sm, blk, 2, 1, bj, st_texs[:])
			run_f32_interp_fixed(sm, blk, 2, 1, bv, st_texs[:])
			testing.expect(t, slice.equal(slice.reinterpret([]u32, bj), slice.reinterpret([]u32, bv)))
			near(t, bj[0], {9.5, 0.0, 0.5, 0.25})
		}
	}
}

@(test)
test_scratch_reuse_clears_channel_images :: proc(t: ^testing.T) {
	scratch: Scratch
	defer scratch_destroy(&scratch)

	img_a := [2]f32{10, 10}
	img_b := [3]f32{7, 7, 7}
	empty_imgs := [1]Channel_Image{{}}
	runs := [4][]Channel_Image {
		{channel_image(img_a[:], 2, 1)},
		nil,
		empty_imgs[:],
		{channel_image(img_b[:], 3, 1)},
	}
	wants := [4][4]f32 {
		{10, 2, 0, 1},
		{0, 1, 0, 1},
		{0, 1, 0, 1},
		{7, 3, 0, 1},
	}

	// 1. run_vertex reusing one Scratch across bound -> unbound -> empty slice -> bound.
	{
		VS :: "#version 310 es\nuniform sampler2D s;\nvoid main() { gl_Position = vec4(textureLod(s, vec2(0.25, 0.5), 0.0).x, float(textureSize(s, 0).x), 0.0, 1.0); }"
		vm, verrs, vok := compile(VS, {profile = .Glsl, stage = .Vertex})
		defer destroy(vm)
		if testing.expectf(t, vok, "vs failed:\n%s", format_errors(verrs, context.temp_allocator)) {
			for texs, r in runs {
				gp: [1][4]f32
				run_vertex_fixed(vm, nil, 1, gp[:], nil, &scratch, texs)
				testing.expectf(t, gp[0] == wants[r], "run_vertex[%d]: got %v, want %v", r, gp[0], wants[r])
			}
		}
	}

	// 2. run_fragment and run_f32 reusing the same Scratch across bound -> unbound -> empty slice -> bound.
	{
		FS :: "#version 310 es\nprecision highp float;\nuniform sampler2D s;\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(textureLod(s, vec2(0.25, 0.5), 0.0).x, float(textureSize(s, 0).x), 0.0, 1.0); }"
		fm, ferrs, fok := compile(FS, {profile = .Glsl, stage = .Fragment})
		defer destroy(fm)
		if testing.expectf(t, fok, "fs failed:\n%s", format_errors(ferrs, context.temp_allocator)) {
			origins := [1][2]i32{{0, 0}}
			quads := Fragment_Quads{count = 1, origin = origins[:]}
			for texs, r in runs {
				t0: [4][4]f32
				targets := [1][][4]f32{t0[:]}
				shaded: [1]Quad_Lanes
				run_fragment_fixed(fm, nil, quads, targets[:], shaded[:], &scratch, texs)
				testing.expectf(t, t0[0] == wants[r], "run_fragment[%d]: got %v, want %v", r, t0[0], wants[r])
			}
			for texs, r in runs {
				px: [1][4]f32
				fp: Fixed_Push
				push, ro := fixed_push(&fp, fm, nil, texs)
				run_f32(&fm.program, push, 1, 1, px[:], &scratch, ro)
				testing.expectf(t, px[0] == wants[r], "run_f32[%d]: got %v, want %v", r, px[0], wants[r])
			}
		}
	}
}

when !ODIN_DISABLE_ASSERT {
	@(test)
	test_lower_sampler_channel_assert_unset :: proc(t: ^testing.T) {
		context.allocator = context.temp_allocator
		src :: "#version 310 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec2(0.5), 0.0); }"
		u, toks, front_ok := module_front(src, {profile = .Glsl, stage = .Fragment}, .Main, .Prelude)
		testing.expect(t, front_ok)
		checked, check_ok := module_check(u, toks)
		testing.expect(t, check_ok)
		checked.channels[0] = 0
		testing.expect_assert_message(t, "oksl: sampler channel out of range")
		_ = build_program(u, &checked)
	}
}

@(test)
test_compute_phase2_diagnostics :: proc(t: ^testing.T) {
	expect_err :: proc(t: ^testing.T, src: string, want: Error_Code, opts := Options{profile = .Glsl, stage = .Compute}, loc := #caller_location) {
		m, errs, ok := compile(src, opts)
		defer destroy(m)
		found := false
		for e in errs {
			if e.code == want {
				found = true
				break
			}
		}
		testing.expectf(t, !ok && found, "expected %v for:\n%s\ngot:\n%s", want, src, format_errors(errs, context.temp_allocator), loc = loc)
	}

	// 1. `shared` outside compute (Fragment, Vertex, Shadertoy, SkSL).
	expect_err(t, "#version 310 es\nprecision highp float;\nshared float s;\nout vec4 o;\nvoid main() { o = vec4(s); }", .Compute_Only, {profile = .Glsl, stage = .Fragment})
	expect_err(t, "#version 310 es\nshared float s;\nvoid main() { gl_Position = vec4(s); }", .Compute_Only, {profile = .Glsl, stage = .Vertex})
	expect_err(t, "shared float s;\nvoid mainImage(out vec4 c, in vec2 fc) { c = vec4(s); }", .Compute_Only, {profile = .Shadertoy})
	expect_err(t, "shared float s;\nhalf4 main(float2 p) { return half4(s); }", .Compute_Only, {profile = .Sksl})

	// 2. `shared` initializers.
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int s = 1;\nvoid main() {}", .Shared_Initializer)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared vec2 a[2] = vec2[2](vec2(0.0), vec2(1.0));\nvoid main() {}", .Shared_Initializer)

	// 3. `shared` combined with invalid qualifiers, layouts, functions, or buffers.
	for bad_decl in ([?]string{
		"const shared int s;",
		"shared const int s;",
		"uniform shared int s;",
		"shared uniform int s;",
		"readonly shared int s;",
		"writeonly shared int s;",
		"coherent shared int s;",
		"volatile shared int s;",
		"restrict shared int s;",
		"shared shared int s;",
		"layout(location = 0) shared int s;",
		"shared buffer B { int a[]; };",
		"layout(std430) shared buffer B { int a[]; };",
		"shared void f() {}",
	}) {
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\n%s\nvoid main() {{}}", bad_decl), .Shared_Qualifier)
	}
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nin shared int s;\nvoid main() {}", .Compute_Stage_Var)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nout shared int s;\nvoid main() {}", .Compute_Stage_Var)

	// 4. `shared` in non-global scopes (local, for-init, param, struct field, buffer member).
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() { shared int x; }", .Shared_Global)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() { for (shared int i = 0; i < 2; i++) {} }", .Shared_Global)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid f(shared int x) {}\nvoid main() {}", .Shared_Global)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nstruct S { shared int x; };\nvoid main() {}", .Shared_Global)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nbuffer B { shared int a[]; };\nvoid main() {}", .Shared_Global)

	// 5. `shared` invalid types (unsized array, opaque sampler/image, struct containing opaque).
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int a[];\nvoid main() {}", .Shared_Type)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared sampler2D s;\nvoid main() {}", .Shared_Type)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared sampler2DArray s;\nvoid main() {}", .Shared_Type)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared image2D im;\nvoid main() {}", .Shared_Type)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nstruct Bad { sampler2D s; };\nshared Bad b;\nvoid main() {}", .Shared_Type)

	// 6. Total `shared` size limit (16384 bytes) and alignment padding.
	{
		// Exact 16384 bytes via 1024 vec4s succeeds.
		m_ok1, e_ok1, ok1 := compile("#version 310 es\nlayout(local_size_x = 4) in;\nshared vec4 a[1024];\nvoid main() { a[0] = vec4(1.0); }", {profile = .Glsl, stage = .Compute})
		defer destroy(m_ok1)
		testing.expectf(t, ok1, "16384B vec4[1024] failed: %s", format_errors(e_ok1, context.temp_allocator))

		// Alignment padding: int (4B -> padded to 16B) + vec4[1023] (16368B) = 16384B exact succeeds.
		m_ok2, e_ok2, ok2 := compile("#version 310 es\nlayout(local_size_x = 4) in;\nshared int pad;\nshared vec4 a[1023];\nvoid main() { pad = 1; a[0] = vec4(float(pad)); }", {profile = .Glsl, stage = .Compute})
		defer destroy(m_ok2)
		testing.expectf(t, ok2, "padded 16384B failed: %s", format_errors(e_ok2, context.temp_allocator))
	}
	// Adding 4 more bytes after padded 16384B -> 16388B fails (would be 16376B without 16B alignment padding).
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int pad;\nshared vec4 a[1023];\nshared int over;\nvoid main() {}", .Shared_Size_Max)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared vec4 a[1025];\nvoid main() {}", .Shared_Size_Max)

	// 7. Barrier stage rules, argument counts, and GLSL ES 3.10 §8.14 control-flow legality.
	for fn_name in ([?]string{"barrier", "memoryBarrierShared", "groupMemoryBarrier"}) {
		expect_err(t, fmt.tprintf("#version 310 es\nprecision highp float;\nout vec4 o;\nvoid main() {{ %s(); o = vec4(1.0); }}", fn_name), .Compute_Only, {profile = .Glsl, stage = .Fragment})
		expect_err(t, fmt.tprintf("#version 310 es\nvoid main() {{ %s(); gl_Position = vec4(1.0); }}", fn_name), .Compute_Only, {profile = .Glsl, stage = .Vertex})
		expect_err(t, fmt.tprintf("void mainImage(out vec4 c, in vec2 fc) {{ %s(); c = vec4(1.0); }}", fn_name), .Compute_Only, {profile = .Shadertoy})
		expect_err(t, fmt.tprintf("half4 main(float2 p) {{ %s(); return half4(1.0); }}", fn_name), .Unknown_Function, {profile = .Sksl})
	}
	for fn_name in ([?]string{"memoryBarrier", "memoryBarrierBuffer", "memoryBarrierImage"}) {
		expect_err(t, fmt.tprintf("half4 main(float2 p) {{ %s(); return half4(1.0); }}", fn_name), .Unknown_Function, {profile = .Sksl})
		expect_err(t, fmt.tprintf("void mainImage(out vec4 c, in vec2 fc) {{ %s(); c = vec4(1.0); }}", fn_name), .Compute_Only, {profile = .Shadertoy})
		// Allowed in GLSL ES 3.10 fragment and vertex stages per §8.15 (SPIR-V OpMemoryBarrier, MSL no-op).
		mf, ef, okf := compile(fmt.tprintf("#version 310 es\nprecision highp float;\nout vec4 o;\nvoid main() {{ %s(); o = vec4(1.0); }}", fn_name), {profile = .Glsl, stage = .Fragment})
		defer destroy(mf)
		testing.expectf(t, okf, "%s in fragment failed: %s", fn_name, format_errors(ef, context.temp_allocator))
		if okf {
			if have_spirv_val() {
				expect_valid_spirv(t, fn_name, mf.spirv)
			}
			testing.expect(t, strings.contains(mf.msl, "((void)0);"))
		}
		mv, ev, okv := compile(fmt.tprintf("#version 310 es\nvoid main() {{ %s(); gl_Position = vec4(1.0); }}", fn_name), {profile = .Glsl, stage = .Vertex})
		defer destroy(mv)
		testing.expectf(t, okv, "%s in vertex failed: %s", fn_name, format_errors(ev, context.temp_allocator))
		if okv && have_spirv_val() {
			expect_valid_spirv(t, fn_name, mv.spirv)
		}
	}
	for fn_name in ([?]string{"barrier", "memoryBarrier", "memoryBarrierShared", "memoryBarrierBuffer", "memoryBarrierImage", "groupMemoryBarrier"}) {
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() {{ %s(1); }}", fn_name), .Arg_Count)
	}
	// ES 3.10 §8.14 permits barrier() inside uniform if/else/switch/for/while/do-while, helpers, and after return.
	{
		CF_SRC :: `#version 310 es
layout(local_size_x = 8) in;
uniform int uMode;
shared uint sh[8];
void sync_helper() { barrier(); }
void main() {
    uint tid = gl_LocalInvocationIndex;
    sh[tid] = tid;
    if (uMode < 0) { return; }
    barrier();
    if (uMode == 0) {
        barrier();
    } else {
        sync_helper();
    }
    switch (uMode) {
    case 0:
        barrier();
        break;
    default:
        barrier();
        break;
    }
    for (int i = 0; i < 2; i++) { barrier(); }
    int w = 0;
    while (w < 1) { barrier(); w++; }
    do { barrier(); } while (false);
}`
		mcf, ecf, okcf := compile(CF_SRC, {profile = .Glsl, stage = .Compute})
		defer destroy(mcf)
		testing.expectf(t, okcf, "uniform control-flow barrier failed: %s", format_errors(ecf, context.temp_allocator))
		if okcf && have_spirv_val() {
			expect_valid_spirv(t, "cf_barrier", mcf.spirv)
		}
	}

	// 8. Atomic operation diagnostics.
	for op in ([?]string{"atomicAdd", "atomicMin", "atomicMax", "atomicAnd", "atomicOr", "atomicXor", "atomicExchange"}) {
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared int s;\nvoid main() {{ %s(s); }}", op), .Arg_Count)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared int s;\nvoid main() {{ %s(s, 1, 2); }}", op), .Arg_Count)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared float s;\nvoid main() {{ %s(s, 1.0); }}", op), .No_Overload)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared bool s;\nvoid main() {{ %s(s, true); }}", op), .No_Overload)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared ivec2 s;\nvoid main() {{ %s(s, ivec2(1)); }}", op), .No_Overload)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nshared uint s;\nvoid main() {{ %s(s, 1); }}", op), .No_Overload)
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() {{ int loc = 0; %s(loc, 1); }}", op), .Atomic_Target)
	}
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int s;\nvoid main() { atomicCompSwap(s, 0); }", .Arg_Count)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int s;\nvoid main() { atomicCompSwap(s, 0, 1, 2); }", .Arg_Count)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared uint s;\nvoid main() { atomicCompSwap(s, 0, 1u); }", .No_Overload)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared uint s;\nvoid main() { atomicCompSwap(s, 0u, 1); }", .No_Overload)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared float s;\nvoid main() { atomicCompSwap(s, 0.0, 1.0); }", .No_Overload)

	// Invalid atomic targets: global non-shared, parameter, uniform, literal, expression, repeated swizzle, readonly & writeonly buffers.
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nint g;\nvoid main() { atomicAdd(g, 1); }", .Atomic_Target)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid f(inout int p) { atomicAdd(p, 1); }\nvoid main() {}", .Atomic_Target)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nuniform int u;\nvoid main() { atomicAdd(u, 1); }", .Atomic_Target)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() { atomicAdd(1, 1); }", .Atomic_Target)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared int s;\nvoid main() { atomicAdd(s + 1, 1); }", .Atomic_Target)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nshared ivec2 s;\nvoid main() { atomicAdd(s.xx[0], 1); }", .Swizzle_Repeat)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\npush B { readonly int* a; } b;\nvoid main() { atomicAdd(b.a[0], 1); }", .Read_Only)
	{
		m_wo, e_wo, ok_wo := compile("#version 310 es\nlayout(local_size_x = 4) in;\npush B { writeonly int* a; } b;\nvoid main() { atomicAdd(b.a[0], 1); }", {profile = .Glsl, stage = .Compute})
		defer destroy(m_wo)
		testing.expect(t, !ok_wo && len(e_wo) == 1 && e_wo[0].code == .Write_Only)
	}

	// 9. Outside ES 3.10 core: atomic_uint counters and imageAtomic* builtins.
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nlayout(binding = 0) uniform atomic_uint c;\nvoid main() {}", .Unsupported_Atomic_Counter)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() { atomic_uint c; }", .Unsupported_Atomic_Counter)
	expect_err(t, "#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() { uint x = atomic_uint(0); }", .Unsupported_Atomic_Counter)
	for fn_name in ([?]string{"atomicCounter", "atomicCounterIncrement", "atomicCounterDecrement", "memoryBarrierAtomicCounter"}) {
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\nvoid main() {{ %s(); }}", fn_name), .Unsupported_Atomic_Counter)
	}
	for fn_name in ([?]string{"imageAtomicAdd", "imageAtomicMin", "imageAtomicMax", "imageAtomicAnd", "imageAtomicOr", "imageAtomicXor", "imageAtomicExchange", "imageAtomicCompSwap"}) {
		expect_err(t, fmt.tprintf("#version 310 es\nlayout(local_size_x = 4) in;\npush P {{ layout(rgba16f) image2D im; }} p;\nvoid main() {{ %s(p.im, ivec2(0), 1u); }}", fn_name), .Unsupported_Image_Atomic)
	}
}

@(test)
test_compute_shared_types_and_zeroing :: proc(t: ^testing.T) {
	// 1. All shared types (bool, int, uint, float, vectors, matrices, arrays, nested structs),
	//    swizzle writes/compositions/indexing, out/inout helpers, and ternary short-circuiting.
	TYPES_SRC :: `#version 310 es
layout(local_size_x = 8) in;

struct Inner {
    bool flag;
    ivec2 pair;
};

struct Outer {
    Inner in_s;
    mat2x3 m;
    uvec4 uv;
};

shared bool sh_b;
shared bvec3 sh_bv;
shared int sh_i;
shared uint sh_u;
shared float sh_f;
shared vec4 sh_v4;
shared mat2 sh_m2;
shared Outer sh_arr[8];
shared uint sh_guard_cnt;

push Out { writeonly uvec4* out_v; } dst;

void write_out_vec2(out vec2 dst_v, float seed) {
    dst_v = vec2(seed + 10.0, seed + 20.0);
}

void bump_inout(inout int x, int delta) {
    x += delta;
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    int dyn = int(tid & 3u);

    if (tid == 0u) {
        sh_b = true;
        sh_bv = bvec3(false, true, true);
        sh_i = 12;
        bump_inout(sh_i, 5);
        sh_u = 7u;
        sh_u++;
        --sh_u;
        sh_f = 2.5;
        sh_v4 = vec4(1.0, 2.0, 3.0, 4.0);
        write_out_vec2(sh_v4.wzyx.yx, 100.0); // writes .z = 110, .w = 120
        sh_v4.wzyx[1] = 50.0;                 // writes .z = 50
        sh_m2 = mat2(1.0, 2.0, 3.0, 4.0);
        sh_m2[1][0] += 10.0;                  // col 1 row 0: 3 -> 13
    }
    sh_arr[tid].in_s.flag = (tid & 1u) == 0u;
    sh_arr[tid].in_s.pair = ivec2(int(tid) * 3, -int(tid));
    sh_arr[tid].m = mat2x3(
        float(tid) + 1.0, 2.0, 3.0,
        4.0, 5.0, float(tid) + 6.0
    );
    sh_arr[tid].uv = uvec4(10u, 20u, 30u, 40u);
    sh_arr[tid].uv.wzyx[dyn] += tid + 1u;

    // Untaken ternary arms must NOT touch shared memory or execute atomics.
    uint skip_sh = false ? sh_arr[tid].uv.x : 99u;
    uint skip_at = false ? atomicAdd(sh_guard_cnt, 1u) : 77u;

    barrier();

    uint peer = (tid + 3u) & 7u;
    Outer p = sh_arr[peer];
    uint flags = (sh_b ? 1u : 0u) | (sh_bv.y ? 2u : 0u) | (p.in_s.flag ? 4u : 0u);
    int sum_i = sh_i + p.in_s.pair.x + p.in_s.pair.y;
    float sum_f = sh_f + sh_v4.x + sh_v4.y + sh_v4.z + sh_v4.w + sh_m2[1][0] + p.m[0][0] + p.m[1][2];
    uint sum_u = sh_u + p.uv.x + p.uv.y + p.uv.z + p.uv.w + skip_sh + skip_at + sh_guard_cnt;
    dst.out_v[tid] = uvec4(flags, uint(sum_i), floatBitsToUint(sum_f), sum_u);
}`
	mt, et, okt := compile(TYPES_SRC, {profile = .Glsl, stage = .Compute})
	defer destroy(mt)
	testing.expectf(t, okt, "shared types compile failed:\n%s", format_errors(et, context.temp_allocator))
	if okt {
		if have_spirv_val() {
			expect_valid_spirv(t, "shared_types", mt.spirv)
		}
		testing.expect(t, strings.contains(mt.msl, "threadgroup uint oksl_sh["))
		out_words := make([]u32, 8 * 4, context.temp_allocator)
		op, osp := span_of(out_words)
		run_compute(&mt.program, mem.ptr_to_bytes(&op), {1, 1, 1}, temp_scratch(), {spans = {osp}})
		for tid in u32(0) ..< 8 {
			peer := (tid + 3) & 7
			want_flags := u32(1 | 2 | (4 if (peer & 1) == 0 else 0))
			want_i := i32(17) + i32(peer) * 3 - i32(peer)
			// sh_f (2.5) + sh_v4 (1 + 2 + 50 + 120 = 173) + sh_m2[1][0] (13) + p.m[0][0] (peer+1) + p.m[1][2] (peer+6)
			want_f := f32(2.5 + 173.0 + 13.0) + f32(peer + 1) + f32(peer + 6)
			// p.uv started (10,20,30,40)=100, plus (peer + 1) added to one component; sh_u=7, skip_sh=99, skip_at=77, sh_guard_cnt=0.
			want_u := u32(7 + 100 + (peer + 1) + 99 + 77 + 0)
			base := tid * 4
			testing.expect_value(t, out_words[base + 0], want_flags)
			testing.expect_value(t, i32(out_words[base + 1]), want_i)
			testing.expect_value(t, transmute(f32)out_words[base + 2], want_f)
			testing.expect_value(t, out_words[base + 3], want_u)
		}
	}

	// 2. Deterministic per-workgroup zeroing of uninitialized `shared` memory on both
	//    single-chunk (local_size_x = 32) and multi-chunk barrier (local_size_x = 128) paths.
	for lsx in ([2]int{32, 128}) {
		zsrc := fmt.tprintf(`#version 310 es
layout(local_size_x = %d) in;
shared uint sh_uninit[%d];
shared uint sh_sum;
push Out {{ writeonly uint* sums; }} dst;
void main() {{
    uint tid = gl_LocalInvocationIndex;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    sh_uninit[tid] += (wg + 1u);
    barrier();
    atomicAdd(sh_sum, sh_uninit[(tid + 7u) %% %du]);
    barrier();
    if (tid == 0u) {{
        dst.sums[wg] = sh_sum;
    }}
}}`, lsx, lsx, lsx)
		mz, ez, okz := compile(zsrc, {profile = .Glsl, stage = .Compute})
		defer destroy(mz)
		testing.expectf(t, okz, "zeroing lsx=%d failed:\n%s", lsx, format_errors(ez, context.temp_allocator))
		if okz {
			sc := temp_scratch()
			resize(&sc.shared, 256)
			slice.fill(sc.shared[:], 0xdeadbeef)
			sums := make([]u32, 6, context.temp_allocator)
			sp_p, sp_span := span_of(sums)
			run_compute(&mz.program, mem.ptr_to_bytes(&sp_p), {3, 2, 1}, sc, {spans = {sp_span}})
			for g in 0 ..< 6 {
				testing.expect_value(t, sums[g], u32((g + 1) * lsx))
			}
		}
	}
}

@(test)
test_compute_barriers_chunks_and_pool :: proc(t: ^testing.T) {
	// 1. Barrier chunk synchronization, live local/mask survival across barrier(),
	//    helper barriers, and uniform hoisting across workgroup sizes 64, 96, 256, and 1024.
	for lsx in ([4]int{64, 96, 256, 1024}) {
		bsrc := fmt.tprintf(`#version 310 es
layout(local_size_x = %d) in;
shared float sh_ring[%d];
push Out {{
    writeonly float* v;
    float uScale;
    int uRounds;
}} dst;

void step_barrier(uint tid, int r, float gain) {{
    float peer = sh_ring[(tid + uint(r * 19 + 65)) %% %du];
    barrier();
    sh_ring[tid] = peer + gain;
    barrier();
}}

void main() {{
    uint tid = gl_LocalInvocationIndex;
    uint wg = gl_WorkGroupID.x;
    float hoisted = dst.uScale * 2.0 + 1.0;
    float live_local = float(tid) * 0.5 + float(wg) * 10.0;
    sh_ring[tid] = float(tid + wg * 100u);
    barrier();
    if ((tid & 1u) == 0u) {{
        live_local += 3.0;
    }}
    for (int r = 0; r < dst.uRounds; r++) {{
        step_barrier(tid, r, hoisted);
    }}
    dst.v[wg * %du + tid] = sh_ring[tid] + live_local;
}}`, lsx, lsx, lsx, lsx)
		mb, eb, okb := compile(bsrc, {profile = .Glsl, stage = .Compute})
		defer destroy(mb)
		testing.expectf(t, okb, "barrier lsx=%d compile failed:\n%s", lsx, format_errors(eb, context.temp_allocator))
		if !okb {
			continue
		}
		if have_spirv_val() {
			expect_valid_spirv(t, "barrier_chunks", mb.spirv)
		}
		testing.expect(t, mb.program.init_len > 0)
		NG :: 5
		out_single := make([]u32, NG * lsx, context.temp_allocator)
		op, osp := span_of(out_single)
		Barrier_Push :: struct {
			v:       u64,
			uScale:  f32,
			uRounds: i32,
		}
		bpush := Barrier_Push{v = op, uScale = 1.5, uRounds = 3}
		run_compute(&mb.program, mem.ptr_to_bytes(&bpush), {NG, 1, 1}, temp_scratch(), {spans = {osp}})

		// Verify exact expected values across all chunks and lanes.
		// Over 3 rounds, shift mod lsx is (0*19+65) + (1*19+65) + (2*19+65) = 65 + 84 + 103 = 252.
		shift := (65 + 84 + 103) % lsx
		f_single := slice.reinterpret([]f32, out_single)
		for wg in 0 ..< NG {
			for tid in 0 ..< lsx {
				src_tid := (tid + shift) % lsx
				want_ring := f32(src_tid + wg * 100) + 3.0 * 4.0
				want_live := f32(tid) * 0.5 + f32(wg) * 10.0 + (3.0 if (tid & 1) == 0 else 0.0)
				testing.expect_value(t, f_single[wg * lsx + tid], want_ring + want_live)
			}
		}

		// Also dispatch over a 4-thread pool via first_group / group_count and verify bit-identical output.
		if lsx == 256 {
			Pool_Task :: struct {
				prog:        ^Program,
				bpush:       Barrier_Push,
				span:        Gpu_Span,
				first_group: int,
				group_count: int,
			}
			worker_proc :: proc(th: ^thread.Thread) {
				task := (^Pool_Task)(th.data)
				sc: Scratch
				defer scratch_destroy(&sc)
				run_compute(task.prog, mem.ptr_to_bytes(&task.bpush), {NG, 1, 1}, &sc, {spans = {task.span}}, task.first_group, task.group_count)
			}
			out_pool := make([]u32, NG * lsx, context.temp_allocator)
			pp, psp := span_of(out_pool)
			ranges := [4][2]int{{0, 1}, {1, 2}, {3, 1}, {4, 1}}
			tasks: [4]Pool_Task
			threads: [4]^thread.Thread
			for i in 0 ..< 4 {
				tasks[i] = {prog = &mb.program, bpush = {v = pp, uScale = 1.5, uRounds = 3}, span = psp, first_group = ranges[i][0], group_count = ranges[i][1]}
				threads[i] = thread.create(worker_proc)
				threads[i].data = &tasks[i]
				thread.start(threads[i])
			}
			for th in threads {
				thread.join(th)
				thread.destroy(th)
			}
			testing.expect(t, slice.equal(out_single, out_pool))
		}
	}

	// 2. dce_program preserves Load_Buf operands feeding Load_Shared, Store_Shared, Atomic_Shared, and Atomic_Buf.
	{
		blocks := [8]Slots{{0, 1}, {1, 4}, {5, 4}, {9, 4}, {13, 4}, {17, 1}, {18, 1}, {19, 1}}
		outputs := [1]Program_Var{{kind = .Stage_Out, slot = 17, n = 1}}
		code := [8]Instr {
			{op = .Load_Buf, n = 4, dst = 1, a = 0, b = 4},
			{op = .Load_Buf, n = 4, dst = 5, a = 0, b = 4},
			{op = .Load_Buf, n = 4, dst = 9, a = 0, b = 4},
			{op = .Load_Buf, n = 4, dst = 13, a = 0, b = 4},
			{op = .Load_Shared, n = 1, k = 1, dst = 17, a = 2, c = 0},                                   // k != 0 -> reads dyn slot a=2 -> block 1[1]
			{op = .Store_Shared, n = 1, k = 1, a = 6, b = 8, c = 0},                                     // reads value a=6 and dyn b=8 -> block 2[1..3]
			{op = .Atomic_Shared, n = 1, k = u8(Atomic_Op.Comp_Swap), dst = 18, a = 10, b = 11, c = 12}, // reads a,b,c = 10..12 -> block 3[1..3]
			{op = .Atomic_Buf, n = 1, k = u8(Atomic_Op.Comp_Swap), dst = 19, a = 13, b = 14, c = 16, d = 0}, // reads a,b,c = 13,14,16 -> block 4[0..3]
		}
		p := Program{code = code[:], num_slots = 20, outputs = outputs[:]}
		dce_program(&p, blocks[:])
		testing.expect_value(t, len(p.code), 8)
		testing.expect(t, p.code[0].op == .Load_Buf && p.code[0].n == 1)
		testing.expect(t, p.code[1].op == .Load_Buf && p.code[1].n == 3)
		testing.expect(t, p.code[2].op == .Load_Buf && p.code[2].n == 3)
		testing.expect(t, p.code[3].op == .Load_Buf && p.code[3].n == 4)
	}

	// 3. Early `return` before `barrier()` across multiple chunks (both workgroup-uniform
	//    early return per GLSL ES 3.10 §8.14 and CPU divergent chunk/lane early return):
	//    returned lanes neither stall the barrier scheduler nor resume after `barrier()`.
	{
		RET_SRC :: `#version 310 es
layout(local_size_x = 160) in;
shared uint sh_data[160];
push Out { writeonly uint* out_v; } dst;
void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wg = gl_WorkGroupID.x;
    uint out_idx = wg * 160u + tid;
    sh_data[tid] = tid + 10u;
    if (wg == 1u) {
        dst.out_v[out_idx] = 9000u + tid;
        return;
    }
    if (wg == 2u && (tid < 64u || (tid & 1u) == 1u)) {
        dst.out_v[out_idx] = 5000u + tid;
        return;
    }
    barrier();
    dst.out_v[out_idx] = sh_data[(tid + 64u) % 160u] + 1000u;
}`
		mr, er, okr := compile(RET_SRC, {profile = .Glsl, stage = .Compute})
		defer destroy(mr)
		testing.expectf(t, okr, "early return barrier failed:\n%s", format_errors(er, context.temp_allocator))
		if okr {
			if have_spirv_val() {
				expect_valid_spirv(t, "early_ret_barrier", mr.spirv)
			}
			out_r := make([]u32, 3 * 160, context.temp_allocator)
			rp, rsp := span_of(out_r)
			run_compute(&mr.program, mem.ptr_to_bytes(&rp), {3, 1, 1}, temp_scratch(), {spans = {rsp}})
			for tid in u32(0) ..< 160 {
				testing.expect_value(t, out_r[0 * 160 + tid], ((tid + 64) % 160) + 10 + 1000)
				testing.expect_value(t, out_r[1 * 160 + tid], 9000 + tid)
				if tid < 64 || (tid & 1) == 1 {
					testing.expect_value(t, out_r[2 * 160 + tid], 5000 + tid)
				} else {
					testing.expect_value(t, out_r[2 * 160 + tid], ((tid + 64) % 160) + 10 + 1000)
				}
			}
		}
	}
}

@(test)
test_compute_atomics_and_testdata :: proc(t: ^testing.T) {
	// 1. Signed vs unsigned Min/Max, Add/And/Or/Xor/Exchange/CompSwap, helper writes_state sequencing,
	//    masked-off lanes, out-of-bounds Atomic_Buf safety, and deterministic (chunk, then lane) CPU order across 160 threads.
	ORDER_SRC :: `#version 310 es
layout(local_size_x = 160) in;

shared uint sh_seq;
shared int sh_imin;
shared int sh_imax;
shared int sh_imin_flip;
shared int sh_imax_flip;
shared int sh_imax_neg;
shared int sh_cas_ord;
shared uint sh_umin;
shared uint sh_umax;
shared int sh_iand;
shared int sh_ior;
shared int sh_ixor;
shared int sh_iexch;
shared int sh_icas;
shared uint sh_uand;
shared uint sh_uor;
shared uint sh_uxor;
shared uint sh_uexch;
shared uint sh_ucas;
shared uint sh_masked;
shared uint sh_side_a;
shared uint sh_side_b;

push P {
    int* iw;
    uint* uw;
} p;

uint helper_write_sh() {
    sh_side_a = 40u;
    return 2u;
}

uint helper_atomic_sh() {
    return atomicAdd(sh_side_b, 30u);
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    if (tid == 0u) {
        sh_imin = 5;
        sh_imax = -5;
        sh_imin_flip = -5;
        sh_imax_flip = 5;
        sh_imax_neg = -5;
        sh_cas_ord = 12;
        sh_umin = 0x80000010u;
        sh_umax = 5u;
        sh_iand = 0xff;
        sh_ior = 0x10;
        sh_ixor = 0x55;
        sh_iexch = -77;
        sh_icas = -12;
        sh_uand = 0xffu;
        sh_uor = 0x10u;
        sh_uxor = 0x55u;
        sh_uexch = 88u;
        sh_ucas = 34u;
        sh_side_a = 10u;
        sh_side_b = 5u;
    }
    barrier();

    p.uw[16u + tid] = atomicAdd(sh_seq, 1u);
    p.uw[176u + tid] = atomicAdd(p.uw[0], 1u);

    if (tid < 3u) {
        atomicAdd(sh_masked, 1u);
    }
    uint unreached_ternary = (tid > 999u) ? atomicAdd(sh_masked, 100u) : 0u;
    if (unreached_ternary != 0u) {
        atomicAdd(sh_masked, 1000u);
    }
    if (tid == 1u) {
        atomicMin(sh_imin, -10);
        atomicMax(sh_imax, 3);
        atomicMin(sh_imin_flip, 3);
        atomicMax(sh_imax_flip, -10);
        atomicMax(sh_imax_neg, -2);
        atomicMin(p.iw[0], -10);
        atomicMax(p.iw[1], 3);
        atomicMin(p.iw[12], 3);
        atomicMax(p.iw[13], -10);
        atomicMax(p.iw[14], -2);
        atomicMin(sh_umin, 5u);
        atomicMax(sh_umax, 0x80000020u);
        atomicMin(p.uw[1], 5u);
        atomicMax(p.uw[2], 0x80000020u);

        // atomicCompSwap evaluation order: compare is captured before data mutates it.
        int cmp_sh = 12;
        int cas_ord_sh = atomicCompSwap(sh_cas_ord, cmp_sh, (cmp_sh = 99) + 1);
        int cmp_buf = 34;
        int cas_ord_buf = atomicCompSwap(p.iw[15], cmp_buf, (cmp_buf = 88) + 1);
        p.iw[16] = cas_ord_sh * 1000 + cmp_sh;
        p.iw[17] = cas_ord_buf * 1000 + cmp_buf;

        int prev_iand = atomicAnd(sh_iand, 0x3c);
        int prev_ior  = atomicOr(sh_ior, 0x05);
        int prev_ixor = atomicXor(sh_ixor, 0x0f);
        int prev_iex  = atomicExchange(sh_iexch, 42);
        int miss_icas = atomicCompSwap(sh_icas, 99, 100);
        int hit_icas  = atomicCompSwap(sh_icas, -12, 73);
        p.iw[4] = prev_iand + prev_ior + prev_ixor + prev_iex + miss_icas + hit_icas;

        int bp_iand = atomicAnd(p.iw[5], 0x3c);
        int bp_ior  = atomicOr(p.iw[6], 0x05);
        int bp_ixor = atomicXor(p.iw[7], 0x0f);
        int bp_iex  = atomicExchange(p.iw[8], 42);
        int bm_icas = atomicCompSwap(p.iw[9], 99, 100);
        int bh_icas = atomicCompSwap(p.iw[9], -12, 73);
        p.iw[10] = bp_iand + bp_ior + bp_ixor + bp_iex + bm_icas + bh_icas;

        uint prev_uand = atomicAnd(sh_uand, 0x3cu);
        uint prev_uor  = atomicOr(sh_uor, 0x05u);
        uint prev_uxor = atomicXor(sh_uxor, 0x0fu);
        uint prev_uex  = atomicExchange(sh_uexch, 91u);
        uint miss_ucas = atomicCompSwap(sh_ucas, 99u, 100u);
        uint hit_ucas  = atomicCompSwap(sh_ucas, 34u, 67u);
        p.uw[7] = prev_uand + prev_uor + prev_uxor + prev_uex + miss_ucas + hit_ucas;

        uint bp_uand = atomicAnd(p.uw[8], 0x3cu);
        uint bp_uor  = atomicOr(p.uw[9], 0x05u);
        uint bp_uxor = atomicXor(p.uw[10], 0x0fu);
        uint bp_uex  = atomicExchange(p.uw[11], 91u);
        uint bm_ucas = atomicCompSwap(p.uw[12], 99u, 100u);
        uint bh_ucas = atomicCompSwap(p.uw[12], 34u, 67u);
        p.uw[13] = bp_uand + bp_uor + bp_uxor + bp_uex + bm_ucas + bh_ucas;

        // Left-to-right sequencing when a helper or direct atomic updates shared.
        uint seq1 = sh_side_a * 100u + helper_write_sh() + sh_side_a;
        uint seq2 = sh_side_b * 100u + helper_atomic_sh() + sh_side_b + atomicAdd(sh_side_b, 4u);
        p.uw[14] = seq1;
        p.uw[15] = seq2 + sh_side_b;

        // Out-of-bounds buffer atomics return 0 and leave valid elements intact.
        int hi_idx = int(tid) + 99999;
        int neg_idx = int(tid) - 10;
        uint oob1 = atomicAdd(p.uw[hi_idx], 7u);
        int oob2 = atomicCompSwap(p.iw[neg_idx], 0, 99);
        p.uw[3] = oob1 + uint(oob2);
    }
    barrier();
    if (tid == 0u) {
        p.iw[2] = sh_imin;
        p.iw[3] = sh_imax;
        p.iw[18] = sh_imin_flip;
        p.iw[19] = sh_imax_flip;
        p.iw[20] = sh_imax_neg;
        p.iw[21] = sh_cas_ord;
        p.iw[11] = sh_iand + sh_ior * 100 + sh_ixor * 10000 + sh_iexch + sh_icas;
        p.uw[4] = sh_umin;
        p.uw[5] = sh_umax;
        p.uw[6] = sh_masked;
        p.uw[336] = sh_uand + sh_uor * 100u + sh_uxor * 10000u + sh_uexch + sh_ucas;
    }
}`
	mo, eo, oko := compile(ORDER_SRC, {profile = .Glsl, stage = .Compute})
	defer destroy(mo)
	testing.expectf(t, oko, "order_src failed:\n%s", format_errors(eo, context.temp_allocator))
	if oko {
		if have_spirv_val() {
			expect_valid_spirv(t, "order_atomics", mo.spirv)
		}
		// Helper calls with writes_state and direct atomics must sequence operands via temporaries in MSL
		// (note 4 added shared ints shifted sh_side_a/sh_side_b to indices 20u/21u).
		testing.expect(t, !strings.contains(mo.msl, "oksl_sh[20u] * 100u) + ok_helper_write_sh"))
		testing.expect(t, !strings.contains(mo.msl, "oksl_sh[21u] * 100u) + ok_helper_atomic_sh"))
		testing.expect(t, !strings.contains(mo.msl, "oksl_sh[21u]) + atomic_fetch_add_explicit"))
		// Used atomic results must route through volatile locals in MSL.
		testing.expect(t, strings.contains(mo.msl, "volatile int _t"))
		testing.expect(t, strings.contains(mo.msl, "volatile uint _t"))

		iw := [22]i32{5, -5, 0, 0, 0, 0xff, 0x10, 0x55, -77, -12, 0, 0, -5, 5, -5, 34, 0, 0, 0, 0, 0, 0}
		uw := make([]u32, 337, context.temp_allocator)
		uw[1] = 0x80000010
		uw[2] = 5
		uw[3] = 0xdead
		uw[8], uw[9], uw[10], uw[11], uw[12] = 0xff, 0x10, 0x55, 88, 34
		ip, isp := span_of(iw[:])
		up, usp := span_of(uw)
		Order_Push :: struct { iw, uw: u64 }
		opush := Order_Push{iw = ip, uw = up}
		run_compute(&mo.program, mem.ptr_to_bytes(&opush), {1, 1, 1}, temp_scratch(), {spans = {isp, usp}})
		testing.expect_value(t, uw[0], u32(160))
		testing.expect_value(t, iw[0], i32(-10))
		testing.expect_value(t, iw[1], i32(3))
		testing.expect_value(t, iw[2], i32(-10))
		testing.expect_value(t, iw[3], i32(3))
		testing.expect_value(t, iw[12], i32(-5))
		testing.expect_value(t, iw[13], i32(5))
		testing.expect_value(t, iw[14], i32(-2))
		testing.expect_value(t, iw[15], i32(89))
		testing.expect_value(t, iw[16], i32(12 * 1000 + 99))
		testing.expect_value(t, iw[17], i32(34 * 1000 + 88))
		testing.expect_value(t, iw[18], i32(-5))
		testing.expect_value(t, iw[19], i32(5))
		testing.expect_value(t, iw[20], i32(-2))
		testing.expect_value(t, iw[21], i32(100))
		want_prev_i := i32(0xff + 0x10 + 0x55 + (-77) + (-12) + (-12))
		want_post_i := i32((0xff & 0x3c) + (0x10 | 0x05) * 100 + (0x55 ~ 0x0f) * 10000 + 42 + 73)
		testing.expect_value(t, iw[4], want_prev_i)
		testing.expect_value(t, iw[5], i32(0xff & 0x3c))
		testing.expect_value(t, iw[6], i32(0x10 | 0x05))
		testing.expect_value(t, iw[7], i32(0x55 ~ 0x0f))
		testing.expect_value(t, iw[8], i32(42))
		testing.expect_value(t, iw[9], i32(73))
		testing.expect_value(t, iw[10], want_prev_i)
		testing.expect_value(t, iw[11], want_post_i)

		want_prev_u := u32(0xff + 0x10 + 0x55 + 88 + 34 + 34)
		want_post_u := u32((0xff & 0x3c) + (0x10 | 0x05) * 100 + (0x55 ~ 0x0f) * 10000 + 91 + 67)
		testing.expect_value(t, uw[1], u32(5))
		testing.expect_value(t, uw[2], u32(0x80000020))
		testing.expect_value(t, uw[3], u32(0))
		testing.expect_value(t, uw[4], u32(5))
		testing.expect_value(t, uw[5], u32(0x80000020))
		testing.expect_value(t, uw[6], u32(3))
		testing.expect_value(t, uw[7], want_prev_u)
		testing.expect_value(t, uw[8], u32(0xff & 0x3c))
		testing.expect_value(t, uw[9], u32(0x10 | 0x05))
		testing.expect_value(t, uw[10], u32(0x55 ~ 0x0f))
		testing.expect_value(t, uw[11], u32(91))
		testing.expect_value(t, uw[12], u32(67))
		testing.expect_value(t, uw[13], want_prev_u)
		testing.expect_value(t, uw[14], u32(10 * 100 + 2 + 40))
		testing.expect_value(t, uw[15], u32(5 * 100 + 5 + 35 + 35 + 39))
		testing.expect_value(t, uw[336], want_post_u)
		for tid in u32(0) ..< 160 {
			testing.expect_value(t, uw[16 + tid], tid)
			testing.expect_value(t, uw[176 + tid], tid)
		}
	}

	// 2. Compile, validate SPIR-V opcodes, verify MSL temporaries & constructs, and run all 11 Phase 2 testdata shaders.
	spv_has_op :: proc(words: []u32, want_op: u32) -> bool {
		i := 5
		for i < len(words) {
			op := words[i] & 0xffff
			wc := int(words[i] >> 16)
			if op == want_op {
				return true
			}
			if wc <= 0 {
				break
			}
			i += wc
		}
		return false
	}
	for name in ([11]string{
		"tile_max.comp", "tile_max_odd.comp", "histogram.comp", "grid_bin.comp", "atomics.comp",
		"probe_65.comp", "probe_eval.comp", "probe_inout.comp", "probe_loop.comp", "probe_old.comp", "probe_return.comp",
	}) {
		path := fmt.tprintf("testdata/%s", name)
		src_bytes, rerr := os.read_entire_file(path, context.temp_allocator)
		testing.expectf(t, rerr == nil, "failed to read %s", path)
		if rerr != nil {
			continue
		}
		m, errs, ok := compile(string(src_bytes), {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		testing.expectf(t, ok, "%s failed:\n%s", name, format_errors(errs, context.temp_allocator))
		if !ok {
			continue
		}
		if have_spirv_val() {
			expect_valid_spirv(t, name, m.spirv)
		}
		testing.expectf(t, strings.contains(m.msl, "threadgroup uint oksl_sh["), "%s missing oksl_sh", name)
		testing.expectf(t, strings.contains(m.msl, "threadgroup_barrier("), "%s missing threadgroup_barrier", name)
		if name == "grid_bin.comp" {
			// Discarded atomic calls must not allocate volatile temporaries.
			testing.expectf(t, !strings.contains(m.msl, "volatile "), "%s emitted unexpected volatile for discarded atomics", name)
		}
		if name == "histogram.comp" {
			// 1 used atomic result + 4 discarded atomic statements -> exactly 1 volatile local.
			testing.expect_value(t, strings.count(m.msl, "volatile uint _t"), 1)
		}
		if name == "probe_eval.comp" || name == "probe_old.comp" {
			testing.expectf(t, strings.contains(m.msl, "volatile uint _t"), "%s missing volatile local workaround", name)
		}
		if name == "atomics.comp" {
			for spv_op in ([?]u32{
				224, // OpControlBarrier
				225, // OpMemoryBarrier
				229, // OpAtomicExchange
				230, // OpAtomicCompareExchange
				234, // OpAtomicIAdd
				236, // OpAtomicSMin
				237, // OpAtomicUMin
				238, // OpAtomicSMax
				239, // OpAtomicUMax
				240, // OpAtomicAnd
				241, // OpAtomicOr
				242, // OpAtomicXor
			}) {
				testing.expectf(t, spv_has_op(m.spirv, spv_op), "atomics.comp missing SPIR-V op %d", spv_op)
			}
			for msl_sub in ([?]string{
				"threadgroup_barrier(mem_flags::mem_threadgroup)",
				"threadgroup_barrier(mem_flags::mem_device)",
				"threadgroup_barrier(mem_flags::mem_texture)",
				"threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture)",
				"(threadgroup atomic_int*)&oksl_sh[",
				"(threadgroup atomic_uint*)&oksl_sh[",
				"(device atomic_int*)&(",
				"(device atomic_uint*)&(",
				"atomic_fetch_add_explicit(",
				"atomic_fetch_min_explicit(",
				"atomic_fetch_max_explicit(",
				"atomic_fetch_and_explicit(",
				"atomic_fetch_or_explicit(",
				"atomic_fetch_xor_explicit(",
				"atomic_exchange_explicit(",
				"oksl_cas(",
			}) {
				testing.expectf(t, strings.contains(m.msl, msl_sub), "atomics.comp missing MSL %q", msl_sub)
			}
		}
		// Verify every declared `_tN` temporary (plain or volatile) in `ok_main` is assigned.
		if main_pos := strings.index(m.msl, "void ok_main("); main_pos >= 0 {
			rest_msl := m.msl[main_pos:]
			end_fn := strings.index(rest_msl, "\n}\n")
			fn_msl := rest_msl[:end_fn] if end_fn >= 0 else rest_msl
			for line in strings.split_lines(fn_msl, context.temp_allocator) {
				trimmed := strings.trim_space(line)
				is_plain_decl := strings.has_suffix(trimmed, " = {};")
				is_vol_decl := strings.has_prefix(trimmed, "volatile ") && strings.has_suffix(trimmed, ";")
				if ix := strings.index(trimmed, " _t"); ix >= 0 && (is_plain_decl || is_vol_decl) {
					rest := trimmed[ix + 1 : len(trimmed) - 1]
					eq := strings.index(rest, " = {}")
					tname := rest[:eq] if eq >= 0 else rest
					testing.expectf(t, strings.contains(fn_msl, fmt.tprintf("(%s = ", tname)), "%s: MSL temp %s declared but unassigned", name, tname)
				}
			}
		}

		// Dispatch a small run on CPU to exercise every instruction path.
		push_bytes := alloc_block(max(m.push.size, 1))
		spans := make([dynamic]Gpu_Span, context.temp_allocator)
		for f in m.push.fields {
			#partial switch f.kind {
			case .Pointer:
				b := make([]u32, 8192, context.temp_allocator)
				if f.readonly {
					for &w, wi in b {
						w = u32((wi * 73 + 19) & 255)
					}
				}
				ptr, sp := span_of(b)
				mem.copy(&push_bytes[f.offset], &ptr, 8)
				append(&spans, sp)
			case .Value:
				switch f.name {
				case "uSize":
					v := [2]u32{32, 32}
					mem.copy(&push_bytes[f.offset], &v, 8)
				case "uCount":
					v := u32(64)
					mem.copy(&push_bytes[f.offset], &v, 4)
				case "uGridSize":
					v := [2]u32{4, 4}
					mem.copy(&push_bytes[f.offset], &v, 8)
				}
			}
		}
		run_compute(&m.program, push_bytes[:m.push.size], {2, 2, 1}, temp_scratch(), {spans = spans[:]})
	}
}

@(test)
test_run_fragment_targets_and_shapes :: proc(t: ^testing.T) {
	MAX_Q :: 17
	MAX_PX :: MAX_Q * 4
	SENTINEL :: [4]f32{-9, -11, -13, -17}
	MASK_SENTINEL :: u32(0xDEAD_BEEF)
	SHADED_SENTINEL :: transmute(Quad_Lanes)u8(0x0F)

	// 1. Multi-target vec4 shader with non-contiguous varyings (2 spans), gl_FragCoord, gl_FrontFacing, derivatives, and discard.
	{
		src := `#version 310 es
precision highp float;
layout(location = 0) in vec2 vA;
layout(location = 3) in vec3 vB;
uniform int uDiscardMask;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
void main() {
    float dx = dFdx(vA.x) + dFdy(vB.y);
    int laneId = int(vB.z);
    if (((uDiscardMask >> laneId) & 1) != 0) {
        discard;
    }
    float ff = gl_FrontFacing ? 1.0 : -1.0;
    o0 = vec4(vA, gl_FragCoord.xy * 0.125);
    o1 = vec4(vB.xy, gl_FragCoord.z, gl_FragCoord.w * ff);
    o2 = vec4(dx, vA.x + vB.x, vA.y - vB.y, ff);
    o3 = vec4(float(laneId), vB.z * 0.5, gl_FragCoord.x + gl_FragCoord.z, 2.5);
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil

		// Determine varying column offsets from `m.program.inputs`.
		off_a, off_b: int
		for iv in m.program.inputs {
			if iv.kind == .Stage_In && iv.location == 0 {
				off_a = int(iv.offset)
			} else if iv.kind == .Stage_In && iv.location == 3 {
				off_b = int(iv.offset)
			}
		}
		vfloats := m.varying_floats

		origin: [MAX_Q][2]i32
		helpers_arr: [MAX_Q]Quad_Lanes
		ff_arr: [MAX_Q]bool
		col_a0, col_a1, col_b0, col_b1, col_b2, depth_col: [MAX_PX]f32
		for q in 0 ..< MAX_Q {
			origin[q] = {i32(q * 2 + 4), i32(10 + (q % 5) * 2)}
			// Mix: no helpers (0x0), partial (0xA, 0x5, 0x1), and full-helper quad (0xF at q == 2).
			h_pat := [5]u8{0x0, 0xA, 0xF, 0x1, 0x6}
			helpers_arr[q] = transmute(Quad_Lanes)h_pat[q % len(h_pat)]
			ff_arr[q] = (q % 3) != 1
			for c in 0 ..< 4 {
				idx := q * 4 + c
				col_a0[idx] = f32(idx) * 0.25 + 1.0
				col_a1[idx] = f32(idx) * -0.5 + 3.0
				col_b0[idx] = f32(q) * 1.5 + f32(c) * 0.125
				col_b1[idx] = f32(c * c) * 0.75 - f32(q) * 0.25
				col_b2[idx] = f32(idx % 20)
				depth_col[idx] = f32(idx + 1) * 0.03125
			}
		}

		ublk := alloc_block(m.block_size)
		q_counts := [?]int{0, 1, 2, 3, 5, 17}
		discard_masks := [?]i32{
			0,
			0b0010_0101, // partial quads
			0x0000_000F, // full quad 0 discarded inside pair (0, 1)
			0x0000_00FF, // full 2-quad pair (0, 1) discarded
			0x0005_5555, // alternating lanes across many quads
		}
		// Target modes: 0=nil, 1..4=1..4 targets, 5=sparse {nil, t1, nil, t3}, 6=unbound 5th target, 7=9 targets (> FRAGMENT_OUTPUTS).
		for qc in q_counts {
			total := qc * 4
			vars := make([]f32, vfloats * total, context.temp_allocator)
			if total > 0 {
				copy(vars[(off_a + 0) * total:], col_a0[:total])
				copy(vars[(off_a + 1) * total:], col_a1[:total])
				copy(vars[(off_b + 0) * total:], col_b0[:total])
				copy(vars[(off_b + 1) * total:], col_b1[:total])
				copy(vars[(off_b + 2) * total:], col_b2[:total])
			}
			for use_helpers in ([2]bool{false, true}) {
				for use_depth_ff in ([2]bool{false, true}) {
					for use_smask in ([2]bool{false, true}) {
						for dmask in discard_masks {
							set_uniform(m, ublk, "uDiscardMask", {f32(dmask)})
							for mode in 0 ..< 8 {
								nt := mode
								if mode == 5 {
									nt = 4
								} else if mode == 6 {
									nt = 5
								} else if mode == 7 {
									nt = 9
								}
								buf_j := make([][MAX_PX][4]f32, nt, context.temp_allocator)
								buf_i := make([][MAX_PX][4]f32, nt, context.temp_allocator)
								tj := make([][][4]f32, nt, context.temp_allocator)
								ti := make([][][4]f32, nt, context.temp_allocator)
								for k in 0 ..< nt {
									for p in 0 ..< MAX_PX {
										buf_j[k][p] = SENTINEL
										buf_i[k][p] = SENTINEL
									}
									if mode == 5 && (k == 0 || k == 2) {
										continue
									}
									tj[k] = buf_j[k][:total]
									ti[k] = buf_i[k][:total]
								}
								quads := Fragment_Quads {
									count        = qc,
									origin       = origin[:qc],
									helpers      = helpers_arr[:qc] if use_helpers else nil,
									depth        = depth_col[:total] if use_depth_ff else nil,
									front_facing = ff_arr[:qc] if use_depth_ff else nil,
									varyings     = vars,
								}
								shaded_j, shaded_i: [MAX_Q]Quad_Lanes
								for q in 0 ..< MAX_Q {
									shaded_j[q] = SHADED_SENTINEL
									shaded_i[q] = SHADED_SENTINEL
								}
								sm_j, sm_i: [MAX_PX]u32
								for p in 0 ..< MAX_PX {
									sm_j[p] = MASK_SENTINEL
									sm_i[p] = MASK_SENTINEL
								}
								fp: Fixed_Push
								push, ro := fixed_push(&fp, m, ublk)
								run_fragment(&m.program, push, quads, tj if nt > 0 else nil, shaded_j[:qc], temp_scratch(), ro, sm_j[:total] if use_smask else nil)
								run_fragment(&p_int, push, quads, ti if nt > 0 else nil, shaded_i[:qc], temp_scratch(), ro, sm_i[:total] if use_smask else nil)
								if !slice.equal(shaded_j[:], shaded_i[:]) {
									testing.expectf(t, false, "shaded mismatch qc=%d mode=%d h=%v df=%v sm=%v d=%x", qc, mode, use_helpers, use_depth_ff, use_smask, dmask)
									return
								}
								for k in 0 ..< nt {
									bj := slice.reinterpret([]u32, buf_j[k][:])
									bi := slice.reinterpret([]u32, buf_i[k][:])
									if !slice.equal(bj, bi) {
										testing.expectf(t, false, "target[%d] mismatch qc=%d mode=%d h=%v df=%v sm=%v d=%x", k, qc, mode, use_helpers, use_depth_ff, use_smask, dmask)
										return
									}
								}
								if mode == 6 && !use_smask {
									// Location 4 is unbound in shader -> shaded lanes receive {0, 0, 0, 1}, others stay SENTINEL.
									for q in 0 ..< qc {
										hm := helpers_arr[q] if use_helpers else {}
										for c in 0 ..< 4 {
											idx := q * 4 + c
											disc := ((u32(dmask) >> u32(idx % 20)) & 1) != 0
											want := SENTINEL if (c in hm || disc) else [4]f32{0, 0, 0, 1}
											testing.expect_value(t, buf_j[4][idx], want)
										}
									}
								}
								if !slice.equal(sm_j[:], sm_i[:]) {
									testing.expectf(t, false, "sample_masks mismatch qc=%d mode=%d", qc, mode)
									return
								}
							}
						}
					}
				}
			}
		}
	}

	// 2. Narrow float outputs: float -> {r, 0, 0, 1}, vec2 -> {r, g, 0, 1}, vec3 -> {r, g, b, 1}.
	{
		src := `#version 310 es
precision highp float;
layout(location = 0) in float vX;
layout(location = 0) out float o1;
layout(location = 1) out vec2 o2;
layout(location = 2) out vec3 o3;
void main() {
    o1 = vX + 1.5;
    o2 = vec2(vX * 2.0, vX - 3.0);
    o3 = vec3(vX, -vX, vX * 0.5 + 4.0);
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "narrow compile failed:\n%s", format_errors(errs, context.temp_allocator))
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil

		origin := [3][2]i32{{0, 0}, {2, 0}, {4, 0}}
		helpers := [3]Quad_Lanes{{1}, {}, {0, 3}}
		vx: [12]f32
		for i in 0 ..< 12 {
			vx[i] = f32(i) * 1.25 - 2.0
		}
		for qc in ([2]int{2, 3}) {
			for use_h in ([2]bool{false, true}) {
				for nt in 1 ..= 3 {
					bj, bi: [3][12][4]f32
					for k in 0 ..< 3 {
						for p in 0 ..< 12 {
							bj[k][p] = SENTINEL
							bi[k][p] = SENTINEL
						}
					}
					tj := make([][][4]f32, nt, context.temp_allocator)
					ti := make([][][4]f32, nt, context.temp_allocator)
					for k in 0 ..< nt {
						tj[k] = bj[k][:qc * 4]
						ti[k] = bi[k][:qc * 4]
					}
					sh_j, sh_i: [3]Quad_Lanes
					quads := Fragment_Quads{count = qc, origin = origin[:qc], helpers = helpers[:qc] if use_h else nil, varyings = vx[:qc * 4]}
					run_fragment(&m.program, nil, quads, tj, sh_j[:qc], temp_scratch())
					run_fragment(&p_int, nil, quads, ti, sh_i[:qc], temp_scratch())
					testing.expect(t, slice.equal(sh_j[:], sh_i[:]))
					for k in 0 ..< nt {
						testing.expect(t, slice.equal(slice.reinterpret([]u32, bj[k][:]), slice.reinterpret([]u32, bi[k][:])))
					}
					for q in 0 ..< qc {
						hm := helpers[q] if use_h else {}
						for c in 0 ..< 4 {
							idx := q * 4 + c
							x := vx[idx]
							if c in hm {
								testing.expect_value(t, bj[0][idx], SENTINEL)
							} else {
								testing.expect_value(t, bj[0][idx], [4]f32{x + 1.5, 0, 0, 1})
								if nt >= 2 {
									testing.expect_value(t, bj[1][idx], [4]f32{x * 2.0, x - 3.0, 0, 1})
								}
								if nt >= 3 {
									testing.expect_value(t, bj[2][idx], [4]f32{x, -x, x * 0.5 + 4.0, 1})
								}
							}
						}
					}
				}
			}
		}
	}

	// 3. Integer fragment outputs (ivec2, uvec4) and explicit gl_SampleMask[0] write.
	{
		src := `#version 310 es
precision highp float;
precision highp int;
layout(location = 0) in float vX;
layout(location = 0) out ivec2 oI;
layout(location = 1) out uvec4 oU;
void main() {
    int k = int(vX);
    gl_SampleMask[0] = (1 << (k & 7)) | 0x100;
    oI = ivec2(-k * 3, k + 100);
    oU = uvec4(uint(k), uint(k * 17 + 5), 0x80000001u, 0xffffffffu);
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "int-out compile failed:\n%s", format_errors(errs, context.temp_allocator))
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil

		origin := [3][2]i32{{0, 0}, {2, 0}, {4, 0}}
		helpers := [3]Quad_Lanes{{2}, {}, {0, 1}}
		vx: [12]f32
		for i in 0 ..< 12 {
			vx[i] = f32(i + 1)
		}
		for use_sm in ([2]bool{false, true}) {
			bj, bi: [2][12][4]f32
			sm_j, sm_i: [12]u32
			sh_j, sh_i: [3]Quad_Lanes
			for p in 0 ..< 12 {
				bj[0][p], bj[1][p] = SENTINEL, SENTINEL
				bi[0][p], bi[1][p] = SENTINEL, SENTINEL
				sm_j[p], sm_i[p] = MASK_SENTINEL, MASK_SENTINEL
			}
			tj := [2][][4]f32{bj[0][:], bj[1][:]}
			ti := [2][][4]f32{bi[0][:], bi[1][:]}
			quads := Fragment_Quads{count = 3, origin = origin[:], helpers = helpers[:], varyings = vx[:]}
			run_fragment(&m.program, nil, quads, tj[:], sh_j[:], temp_scratch(), {}, sm_j[:] if use_sm else nil)
			run_fragment(&p_int, nil, quads, ti[:], sh_i[:], temp_scratch(), {}, sm_i[:] if use_sm else nil)
			testing.expect(t, slice.equal(sh_j[:], sh_i[:]))
			testing.expect(t, slice.equal(slice.reinterpret([]u32, bj[0][:]), slice.reinterpret([]u32, bi[0][:])))
			testing.expect(t, slice.equal(slice.reinterpret([]u32, bj[1][:]), slice.reinterpret([]u32, bi[1][:])))
			testing.expect(t, slice.equal(sm_j[:], sm_i[:]))
		}
	}

	// 4. Odd quad counts (1 and 3 quads) execute only active lanes on the trailing quad for both texture() and texelFetch().
	{
		src := `#version 310 es
precision highp float;
in vec2 vUV;
uniform sampler2D s0;
uniform sampler2D s1;
layout(location = 0) out vec4 o;
void main() {
    vec4 a = texture(s0, vUV);
    vec4 b = texelFetch(s1, ivec2(gl_FragCoord.xy), 0);
    o = a + b;
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "odd-quad sampler compile failed:\n%s", format_errors(errs, context.temp_allocator))
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil

		origins := [3][2]i32{{2, 0}, {4, 0}, {6, 2}}
		texs := [2]Channel_Image{make_uv_channel(16, 16, 0), make_uv_channel(16, 16, 1)}
		fp: Fixed_Push
		push, ro := fixed_push(&fp, m, nil, texs[:])
		scratch := temp_scratch()
		for count in ([2]int{1, 3}) {
			n_px := count * 4
			vars := make([]f32, 2 * n_px, context.temp_allocator)
			for q in 0 ..< count {
				for i in 0 ..< 4 {
					p := q * 4 + i
					vars[0 * n_px + p] = (f32(p) + 0.5) / 16.0
					vars[1 * n_px + p] = 0.375
				}
			}
			tj_buf, ti_buf: [16][4]f32
			for p in 0 ..< 16 {
				tj_buf[p], ti_buf[p] = SENTINEL, SENTINEL
			}
			sh_j, sh_i: [3]Quad_Lanes
			tj := [1][][4]f32{tj_buf[:n_px]}
			ti := [1][][4]f32{ti_buf[:n_px]}
			quads := Fragment_Quads{count = count, origin = origins[:count], varyings = vars}
			run_fragment(&m.program, push, quads, tj[:], sh_j[:count], scratch, ro)
			run_fragment(&p_int, push, quads, ti[:], sh_i[:count], scratch, ro)
			testing.expect(t, slice.equal(sh_j[:count], sh_i[:count]))
			testing.expect(t, slice.equal(slice.reinterpret([]u32, tj_buf[:]), slice.reinterpret([]u32, ti_buf[:])))
			for q in 0 ..< count {
				for i in 0 ..< 4 {
					p := q * 4 + i
					u := (f32(p) + 0.5) / 16.0
					px := origins[q].x + i32(i & 1)
					py := origins[q].y + i32((i >> 1) & 1)
					want := [4]f32{u + (f32(px) + 0.5) / 16.0, 0.375 + (f32(py) + 0.5) / 16.0, 0, 1}
					testing.expectf(t, tj_buf[p] == want, "count=%d p=%d: got %v, want %v", count, p, tj_buf[p], want)
				}
			}
			for p in n_px ..< 16 {
				testing.expect_value(t, tj_buf[p], SENTINEL)
			}
		}
	}
}

@(test)
test_jit_init_const_and_mixed :: proc(t: ^testing.T) {
	scratch := temp_scratch()

	// 1. Pure-constant hoisted init matches interpreter.
	{
		src := `#version 310 es
precision highp float;
layout(location = 0) out vec4 o;
void main() {
    mat2 m = mat2(1.5, -2.0, 3.0, 0.5) * mat2(2.0, 1.0, -0.5, 4.0);
    vec2 p = m * (gl_FragCoord.xy * 0.25 + vec2(0.125, -0.375));
    float s = sin(0.5) + cos(1.25) + exp2(1.5);
    o = vec4(p, s, m[0][1] + m[1][0]);
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "pure-const init compile failed:\n%s", format_errors(errs, context.temp_allocator))
		oj, oi: [12][4]f32
		run_f32(&m.program, nil, 4, 3, oj[:], scratch)
		run_f32_interp(&m.program, nil, 4, 3, oi[:], scratch, {})
		testing.expect(t, slice.equal(slice.reinterpret([]u32, oj[:]), slice.reinterpret([]u32, oi[:])))
	}

	// 2. Mixed constant + push/buffer dynamic init reused across multiple draws on the same Scratch.
	{
		src := `#version 310 es
precision highp float;
push P {
    vec2 uScale;
    readonly float* b;
} p;
layout(location = 0) out vec4 o;
void main() {
    float c = sin(0.75) * 4.0 + 2.5;
    vec2 u = p.uScale * 3.0 + vec2(c, -c);
    float h = p.b[0] * p.uScale.x + p.b[1];
    o = vec4(u + gl_FragCoord.xy * 0.125, h, c);
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "mixed init compile failed:\n%s", format_errors(errs, context.temp_allocator))
		when JIT_ENABLED {
			testing.expect(t, m.program.jit_init != nil)
		}
		Init_Push :: struct {
			uScale: [2]f32,
			b:      u64,
		}
		for step in 0 ..< 4 {
			bdata := [2]f32{f32(step * 3 + 1) * 0.5, f32(step * 5 - 2) * 0.25}
			bp, bsp := span_of(bdata[:])
			ipush := Init_Push{uScale = {f32(step) * 1.5 - 1.0, f32(step) * -0.75 + 2.0}, b = bp}
			oj, oi: [12][4]f32
			run_f32(&m.program, mem.ptr_to_bytes(&ipush), 4, 3, oj[:], scratch, {spans = {bsp}})
			run_f32_interp(&m.program, mem.ptr_to_bytes(&ipush), 4, 3, oi[:], scratch, {spans = {bsp}})
			testing.expectf(t, slice.equal(slice.reinterpret([]u32, oj[:]), slice.reinterpret([]u32, oi[:])), "mixed init mismatch at step %d", step)
		}
	}

	// 3. Reusing the same Scratch from bound textures -> unbound -> partial bound textures.
	{
		src := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
layout(location = 0) out vec4 o;
void main() {
    o = textureLod(s0, vec2(0.5), 0.0) + textureLod(s1, vec2(0.5), 0.0) * 2.0;
}`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "chan reuse compile failed:\n%s", format_errors(errs, context.temp_allocator))

		tex0 := [4]f32{1, 2, 3, 4}
		tex1 := [4]f32{10, 20, 30, 40}
		both_imgs := [2]Channel_Image{
			{data = tex0[:], width = 1, height = 1, components = 4},
			{data = tex1[:], width = 1, height = 1, components = 4},
		}
		one_img := [1]Channel_Image{
			{data = tex0[:], width = 1, height = 1, components = 4},
		}
		for texs in ([3][]Channel_Image{both_imgs[:], nil, one_img[:]}) {
			oj, oi: [1][4]f32
			fp: Fixed_Push
			push, ro := fixed_push(&fp, m, nil, texs)
			run_f32(&m.program, push, 1, 1, oj[:], scratch, ro)
			run_f32_interp(&m.program, push, 1, 1, oi[:], scratch, ro)
			testing.expect_value(t, oj[0], oi[0])
		}
	}
}

// An integer division between two masked stores in one block: its
// operands read into scratch registers, the exec mask's lanes among them on
// both JITs (ymm7; v14, v15), so the store after it reloads them. The JIT
// against the interpreter, bit for bit.
@(test)
test_jit_div_between_stores :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
out vec4 o;
void main() {
    int i = int(gl_FragCoord.x);
    int j = int(gl_FragCoord.y) * 3 + 1;
    uint u = uint(gl_FragCoord.x) * 7u + 5u;
    uint v = uint(gl_FragCoord.y) + 2u;
    vec4 acc = vec4(-1.0);
    if (((i + int(gl_FragCoord.y)) & 1) == 0) {
        acc.x = 2.0;
        int q = i / j;
        acc.y = float(q) + 0.5;
        uint r = u % v;
        acc.z = float(r) + 0.25;
        acc.w = float(i % j) + 0.125;
    }
    o = acc;
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	when JIT_ENABLED {
		testing.expect_value(t, m.program.jit_body != nil, jit_ready)
	}
	W, H :: 16, 8
	oj := make([][4]f32, W * H, context.temp_allocator)
	oi := make([][4]f32, W * H, context.temp_allocator)
	run_f32(&m.program, nil, W, H, oj, temp_scratch())
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	run_f32(&m.program, nil, W, H, oi, temp_scratch())
	m.program.jit_body, m.program.jit_init = sb, si
	for i in 0 ..< W * H {
		testing.expectf(t, transmute([4]u32)oj[i] == transmute([4]u32)oi[i], "pixel %d: jit %v interp %v", i, oj[i], oi[i])
	}
}

@(test)
test_jit_idiv_irem :: proc(t: ^testing.T) {
	EDGES_N :: 33
	edges := [EDGES_N]u32 {
		0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 255, 65535, 65536, 65537, 1_000_003,
		0x7FFF_FFFD, 0x7FFF_FFFE, 0x7FFF_FFFF,
		0x8000_0000, 0x8000_0001, 0x8000_0002,
		0xAAAA_AAAA, 0x5555_5555, 0xC000_0000, 0xFFFF_0000,
		0xFFFF_FFF9, 0xFFFF_FFFD, 0xFFFF_FFFE, 0xFFFF_FFFF,
	}
	EDGE_PAIRS :: EDGES_N * EDGES_N
	RAND_PAIRS :: 262_144
	W :: 512
	H :: (EDGE_PAIRS + RAND_PAIRS + W - 1) / W
	TOTAL :: W * H

	in_ab := make([]u32, TOTAL * 2, context.temp_allocator)
	p := 0
	for a in edges {
		for b in edges {
			in_ab[p * 2 + 0] = a
			in_ab[p * 2 + 1] = b
			p += 1
		}
	}
	rng := u64(0x9E37_79B9_7F4A_7C15)
	next_u32 :: #force_inline proc(s: ^u64) -> u32 {
		x := s^
		x ~= x << 13
		x ~= x >> 7
		x ~= x << 17
		s^ = x
		return u32(x >> 32) ~ u32(x)
	}
	for ; p < TOTAL; p += 1 {
		a := next_u32(&rng)
		b := next_u32(&rng)
		// Bias part of the stream toward high-bit u32s, small divisors, and signed extremes.
		switch p & 7 {
		case 1:
			a |= 0x8000_0000
			b = b & 7 // includes 0, 1, 2..7
		case 2:
			b |= 0x8000_0000
		case 3:
			a = 0x8000_0000 + (a & 3) - 1
			b = 0xFFFF_FFFF - (b & 3) // includes -1, -2, -3, -4
		case 4:
			b = (b % 31)
		}
		in_ab[p * 2 + 0] = a
		in_ab[p * 2 + 1] = b
	}

	// Fragment shader (compiled by x86-64 AVX2 JIT): scalar + vector (ivec4/uvec4) + live BB cache + init-hoisted div/rem.
	src := `#version 310 es
precision highp float;
precision highp int;
push P {
    ivec2 uInit;
    readonly uint* ab;
} p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;

vec2 pack32(uint v) {
    return vec2(float(v & 0xFFFFu), float(v >> 16u));
}

void main() {
    uint idx = uint(int(gl_FragCoord.y) * 512 + int(gl_FragCoord.x));
    uint ua = p.ab[idx * 2u + 0u];
    uint ub = p.ab[idx * 2u + 1u];
    int ia = int(ua);
    int ib = int(ub);

    // Uniform-only divisions hoist into jit_init.
    uint init_mix = uint(p.uInit.x / p.uInit.y) ^ (uint(p.uInit.x % p.uInit.y) << 8u)
        ^ (uint(p.uInit.x) / uint(p.uInit.y)) ^ ((uint(p.uInit.x) % uint(p.uInit.y)) << 16u);

    // Keep live values around the divisions to stress the BB register cache (ymm8..15).
    uint keep0 = ua ^ 0x13579BDFu;
    int keep1 = ia + 12345;
    int iq = ia / ib;
    int ir = ia % ib;
    uint uq = ua / ub;
    uint ur = ua % ub;

    ivec4 iv_a = ivec4(ia, -ia, ia ^ 0x55555555, ib);
    ivec4 iv_b = ivec4(ib, ib, -ib, ia);
    ivec4 iv_q = iv_a / iv_b;
    ivec4 iv_r = iv_a % iv_b;

    uvec4 uv_a = uvec4(ua, ~ua, ua ^ 0x80000000u, ub);
    uvec4 uv_b = uvec4(ub, ub | 1u, ub >> 1u, ua);
    uvec4 uv_q = uv_a / uv_b;
    uvec4 uv_r = uv_a % uv_b;

    uint vec_mix = uint(iv_q.x ^ iv_q.y ^ iv_q.z ^ iv_q.w)
        ^ (uint(iv_r.x ^ iv_r.y ^ iv_r.z ^ iv_r.w) * 3u)
        ^ (uv_q.x ^ (uv_q.y << 1u) ^ (uv_q.z >> 1u) ^ uv_q.w)
        ^ ((uv_r.x ^ uv_r.y ^ uv_r.z ^ uv_r.w) * 7u)
        ^ (keep0 + uint(keep1));

    o0 = vec4(pack32(uint(iq)), pack32(uint(ir)));
    o1 = vec4(pack32(uq), pack32(ur));
    o2 = vec4(pack32(vec_mix), pack32(init_mix));
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "idiv fragment compile failed:\n%s", format_errors(errs, context.temp_allocator))
	when JIT_ENABLED {
		testing.expect(t, m.program.jit_body != nil)
	}

	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	Idiv_Push :: struct {
		uInit: [2]i32,
		ab:    u64,
	}
	abp, absp := span_of(in_ab)
	ipush := Idiv_Push{uInit = {-100_003, 37}, ab = abp}

	t0_j := make([][4]f32, TOTAL, context.temp_allocator)
	t1_j := make([][4]f32, TOTAL, context.temp_allocator)
	t2_j := make([][4]f32, TOTAL, context.temp_allocator)
	t0_i := make([][4]f32, TOTAL, context.temp_allocator)
	t1_i := make([][4]f32, TOTAL, context.temp_allocator)
	t2_i := make([][4]f32, TOTAL, context.temp_allocator)
	tj := [3][][4]f32{t0_j, t1_j, t2_j}
	ti := [3][][4]f32{t0_i, t1_i, t2_i}

	run_targets(&m.program, mem.ptr_to_bytes(&ipush), W, H, tj[:], temp_scratch(), {spans = {absp}})
	run_targets(&p_int, mem.ptr_to_bytes(&ipush), W, H, ti[:], temp_scratch(), {spans = {absp}})

	unpack32 :: #force_inline proc(lo, hi: f32) -> u32 {
		return u32(lo) | (u32(hi) << 16)
	}
	read_row :: #force_inline proc(t0, t1: [][4]f32, idx: int) -> [4]u32 {
		c0, c1 := t0[idx], t1[idx]
		return {unpack32(c0.x, c0.y), unpack32(c0.z, c0.w), unpack32(c1.x, c1.y), unpack32(c1.z, c1.w)}
	}

	for idx in 0 ..< TOTAL {
		ua := in_ab[idx * 2 + 0]
		ub := in_ab[idx * 2 + 1]
		rj := read_row(t0_j, t1_j, idx)
		ri := read_row(t0_i, t1_i, idx)
		vj := unpack32(t2_j[idx].x, t2_j[idx].y)
		vi := unpack32(t2_i[idx].x, t2_i[idx].y)
		hj := unpack32(t2_j[idx].z, t2_j[idx].w)
		hi := unpack32(t2_i[idx].z, t2_i[idx].w)
		if rj != ri || vj != vi || hj != hi {
			testing.expectf(
				t,
				false,
				"idiv/irem JIT != interp at idx=%d (a=0x%08x, b=0x%08x): jit=%v/%08x/%08x interp=%v/%08x/%08x",
				idx, ua, ub, rj, vj, hj, ri, vi, hi,
			)
			return
		}
		if rj[0] != bin_lane(ua, ub, .I_Div) ||
		   rj[1] != bin_lane(ua, ub, .I_Rem) ||
		   rj[2] != bin_lane(ua, ub, .U_Div) ||
		   rj[3] != bin_lane(ua, ub, .U_Rem) {
			testing.expectf(t, false, "bin_lane mismatch at idx=%d (a=0x%08x, b=0x%08x): got %v", idx, ua, ub, rj)
			return
		}
	}

	// Explicit marquee checks on the edge pairs at the front of `in_ab`.
	find_edge :: proc(edges: []u32, t0, t1: [][4]f32, a, b: u32) -> [4]u32 {
		for ea, ia in edges {
			if ea == a {
				for eb, ib in edges {
					if eb == b {
						return read_row(t0, t1, ia * len(edges) + ib)
					}
				}
			}
		}
		return {}
	}
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0x8000_0000, 0), [4]u32{0, 0, 0, 0})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0xFFFF_FFFF, 0), [4]u32{0, 0, 0, 0})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0x8000_0000, 0xFFFF_FFFF), [4]u32{0x8000_0000, 0, 0, 0x8000_0000})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0xFFFF_FFFF, 1), [4]u32{0xFFFF_FFFF, 0, 0xFFFF_FFFF, 0})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0x8000_0000, 1), [4]u32{0x8000_0000, 0, 0x8000_0000, 0})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0xFFFF_FFFF, 2), [4]u32{0, 0xFFFF_FFFF, 0x7FFF_FFFF, 1})
	testing.expect_value(t, find_edge(edges[:], t0_j, t1_j, 0xFFFF_FFFF, 0x8000_0000), [4]u32{0, 0xFFFF_FFFF, 1, 0x7FFF_FFFF})
}

@(test)
test_run_targets_region_sized :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
layout(location = 0) in vec2 vUV;
layout(location = 1) in vec3 vVar;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec2 o2;
void main() {
    int ix = int(gl_FragCoord.x);
    int iy = int(gl_FragCoord.y);
    if ((ix >= 16 && ix < 24 && ((ix + iy) & 3) == 1) || (ix == 2 && iy == 3)) {
        discard;
    }
    float curve = vUV.x * vUV.x * 13.0 + vUV.y * gl_FragCoord.x * 0.25 + vVar.x * vVar.y;
    float dx = dFdx(curve);
    float dy = dFdy(curve);
    float fw = fwidth(vUV.x * gl_FragCoord.y * 0.125 + vVar.z);
    o0 = vec4(gl_FragCoord.xy * 0.0625, dx, dy);
    o1 = vec4(vUV, fw, vVar.x + vVar.y + gl_FragCoord.w);
    o2 = vec2(dx - dy + vVar.z, gl_FragCoord.x + gl_FragCoord.y * 0.5);
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "region_targets shader compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	varyings := [2]Varying {
		{}, // populated per layer size below
		{a = {0.25, -0.5, 1.25, 0}, dx = {0.03125, 0.015625, -0.0078125, 0}, dy = {-0.015625, 0.0625, 0.03125, 0}},
	}
	SENTINEL :: [4]f32{-12345.0, 67890.0, -42.5, 999.25}
	scratch := temp_scratch()

	Region_Case :: struct {
		x, y, w, h: int,
	}

	for dims in ([2][2]int{{40, 70}, {37, 67}}) {
		W, H := dims[0], dims[1]
		varyings[0] = {
			a  = {0, 0, 0, 0},
			dx = {1.0 / f32(W), 0, 0, 0},
			dy = {0, 1.0 / f32(H), 0, 0},
		}
		for use_vars in ([2]bool{false, true}) {
			vars_slice := varyings[:] if use_vars else nil

			ref_j, ref_i: [3][][4]f32
			for k in 0 ..< 3 {
				ref_j[k] = make([][4]f32, W * H, context.temp_allocator)
				ref_i[k] = make([][4]f32, W * H, context.temp_allocator)
				for &px in ref_j[k] {px = SENTINEL}
				for &px in ref_i[k] {px = SENTINEL}
			}
			run_targets(&m.program, nil, W, H, ref_j[:], scratch, {varyings = vars_slice})
			run_targets(&p_int, nil, W, H, ref_i[:], scratch, {varyings = vars_slice})
			for k in 0 ..< 3 {
				testing.expect(t, slice.equal(slice.reinterpret([]u32, ref_j[k]), slice.reinterpret([]u32, ref_i[k])))
			}

			regions := make([dynamic]Region_Case, 0, 16, context.temp_allocator)
			// 32-row full-width bands including shorter last band (o3d's exact call pattern).
			for by := 0; by < H; by += 32 {
				append(&regions, Region_Case{0, by, W, min(32, H - by)})
			}
			// 1-row bands at top, odd row, interior, and bottom.
			append(&regions, Region_Case{0, 0, W, 1})
			append(&regions, Region_Case{0, 1, W, 1})
			append(&regions, Region_Case{0, 33, W, 1})
			append(&regions, Region_Case{0, H - 1, W, 1})
			// Aligned interior region with x > 0, y > 0 (hits full_tile fast path in both 8x8 interpreter and 4x2 JIT).
			append(&regions, Region_Case{8, 8, 24, 16})
			// Unaligned sub-regions with x > 0, y > 0, odd starts and odd sizes.
			append(&regions, Region_Case{5, 7, 23, 19})
			append(&regions, Region_Case{3, 12, W - 4, 21})

			crop_ref := make([][4]f32, W * H, context.temp_allocator)
			check_crop :: proc(t: ^testing.T, got, full: [][4]f32, W: int, rc: Region_Case, tmp: [][4]f32) {
				n := rc.w * rc.h
				for ry in 0 ..< rc.h {
					copy(tmp[ry * rc.w:(ry + 1) * rc.w], full[(rc.y + ry) * W + rc.x:][:rc.w])
				}
				if !slice.equal(slice.reinterpret([]u32, got[:n]), slice.reinterpret([]u32, tmp[:n])) {
					testing.expectf(t, false, "region crop mismatch for W=%d rc=%v", W, rc)
				}
			}

			for rc in regions {
				n := rc.w * rc.h
				ropts := Run_Options{
					x              = rc.x,
					y              = rc.y,
					w              = rc.w,
					h              = rc.h,
					region_targets = true,
					varyings       = vars_slice,
				}

				for prog in ([2]^Program{&m.program, &p_int}) {
					// run_f32 (with extra tail elements to verify nothing writes past w * h).
					f32_buf := make([][4]f32, n + 7, context.temp_allocator)
					for &px in f32_buf {px = SENTINEL}
					run_f32(prog, nil, W, H, f32_buf, scratch, ropts)
					check_crop(t, f32_buf[:n], ref_j[0], W, rc, crop_ref)
					for tail_px in f32_buf[n:] {
						testing.expect_value(t, tail_px, SENTINEL)
					}

					// 1, 2, and 3 targets with nil entries (including {nil, b1, b2} like o3d's far plane).
					Mask3 :: bit_set[0 ..< 3;u8]
					for mask in ([6]Mask3{{0}, {0, 1}, {1}, {1, 2}, {0, 2}, {0, 1, 2}}) {
						bs: [3][][4]f32
						tlen := 1
						if 2 in mask {
							tlen = 3
						} else if 1 in mask {
							tlen = 2
						}
						for k in 0 ..< tlen {
							if k in mask {
								bs[k] = make([][4]f32, n, context.temp_allocator)
								for &px in bs[k] {px = SENTINEL}
							}
						}
						run_targets(prog, nil, W, H, bs[:tlen], scratch, ropts)
						for k in 0 ..< tlen {
							if k in mask {
								check_crop(t, bs[k], ref_j[k], W, rc, crop_ref)
							}
						}
					}
				}
			}
		}
	}
}

@(test)
test_region_targets_ensure_no_region_w :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets requires opts.w > 0 and opts.h > 0")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {w = 0, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_no_region_h :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	m.program.jit_body, m.program.jit_init = nil, nil
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets requires opts.w > 0 and opts.h > 0")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {w = 4, h = 0, region_targets = true})
}

@(test)
test_region_targets_ensure_neg_x :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets region lies outside the layer")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {x = -1, y = 0, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_neg_y :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets region lies outside the layer")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {x = 0, y = -1, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_outside_x :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets region lies outside the layer")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {x = 5, y = 0, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_outside_y :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [16][4]f32
	targets := [1][][4]f32{buf[:]}
	testing.expect_assert_message(t, "oksl: region_targets region lies outside the layer")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {x = 0, y = 5, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_short_target :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [15][4]f32
	targets := [2][][4]f32{nil, buf[:]}
	testing.expect_assert_message(t, "oksl: target is shorter than opts.w * opts.h")
	run_targets_fixed(m, nil, 8, 8, targets[:], nil, {x = 2, y = 2, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_short_run_f32 :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [15][4]f32
	testing.expect_assert_message(t, "oksl: target is shorter than opts.w * opts.h")
	run_f32_fixed(m, nil, 8, 8, buf[:], nil, {x = 0, y = 0, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_nil_run_f32 :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	testing.expect_assert_message(t, "oksl: target is shorter than opts.w * opts.h")
	run_f32_fixed(m, nil, 8, 8, nil, nil, {x = 0, y = 0, w = 4, h = 4, region_targets = true})
}

@(test)
test_region_targets_ensure_run_rgba8 :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t)
	buf: [64]u8
	testing.expect_assert_message(t, "oksl: region_targets applies to float targets (run_f32 and run_targets), not run")
	run_fixed(m, nil, 8, 8, buf[:], 16, nil, {x = 0, y = 0, w = 4, h = 4, region_targets = true})
}

// A bounds check failing: ud2 (SIGILL, 4 on POSIX and in Windows' C
// runtime; Windows raises an array-bounds exception, which the test runner
// counts as SIGILL) on x86-64, brk (SIGTRAP, 5) on arm64.
@(private = "file")
BOUNDS_TRAP :: i32(4) when ODIN_ARCH == .amd64 else i32(5)

@(private = "file")
SHORT_SRC :: "#version 310 es\nprecision highp float;\nlayout(location = 0) out vec4 o;\nlayout(location = 1) out vec2 p;\nvoid main() { o = vec4(1); p = vec2(2); }"

// Without region_targets, a target shorter than width * height traps before
// the run writes anything (run_f32, and run_targets' second location).
@(test)
test_runner_short_target_traps :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, SHORT_SRC)
	buf: [15][4]f32
	testing.expect_signal(t, BOUNDS_TRAP)
	run_f32(&m.program, nil, 4, 4, buf[:], temp_scratch())
}

@(test)
test_runner_short_second_target_traps :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, SHORT_SRC)
	a: [16][4]f32
	b: [15][4]f32
	targets := [2][][4]f32{a[:], b[:]}
	testing.expect_signal(t, BOUNDS_TRAP)
	run_targets(&m.program, nil, 4, 4, targets[:], temp_scratch())
}

// run's RGBA8 output one byte short of its last row at an odd stride.
@(test)
test_runner_short_rgba8_traps :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, SHORT_SRC)
	buf: [3 * 19 + 4 * 4 - 1]u8
	testing.expect_signal(t, BOUNDS_TRAP)
	run(&m.program, nil, 4, 4, buf[:], 19, temp_scratch())
}

@(test)
test_runner_run_region_sampler_lanes :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
layout(location = 0) in vec2 vUV;
uniform sampler2D s0;
uniform sampler2D s1;
layout(location = 0) out vec4 o;
void main() {
    vec4 a = texture(s0, vUV);
    vec4 b = texelFetch(s1, ivec2(gl_FragCoord.xy), 0);
    o = a + b;
}`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "region sampler compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	SENTINEL :: [4]f32{-77.0, 88.0, -99.0, 11.0}
	scratch := temp_scratch()

	Rect :: struct {
		x, y, w, h: int,
	}
	for dims in ([4][2]int{{5, 5}, {9, 7}, {13, 11}, {12, 10}}) {
		LW, LH := dims[0], dims[1]
		texs := [2]Channel_Image{make_uv_channel(LW, LH, 0), make_uv_channel(LW, LH, 1)}
		fp: Fixed_Push
		push, base_ro := fixed_push(&fp, m, nil, texs[:])
		rects := [?]Rect {
			{0, 0, LW, LH},
			{1, 1, 4, 2},
			{1, 1, 1, 1},
			{1, 1, 2, 3},
			{3, 1, LW - 4, LH - 2},
			{0, 1, 5, 3},
		}
		for rc in rects {
			if rc.w <= 0 || rc.h <= 0 || rc.x + rc.w > LW || rc.y + rc.h > LH {
				continue
			}
			full_j := make([][4]f32, LW * LH, context.temp_allocator)
			full_i := make([][4]f32, LW * LH, context.temp_allocator)
			for use_reg in ([2]bool{false, true}) {
				n_out := rc.w * rc.h if use_reg else LW * LH
				bj := make([][4]f32, n_out, context.temp_allocator)
				bi := make([][4]f32, n_out, context.temp_allocator)
				for &px in bj {px = SENTINEL}
				for &px in bi {px = SENTINEL}
				tj := [1][][4]f32{bj}
				ti := [1][][4]f32{bi}

				opts := base_ro
				opts.x, opts.y, opts.w, opts.h = rc.x, rc.y, rc.w, rc.h
				opts.region_targets = use_reg

				run_targets(&m.program, push, LW, LH, tj[:], scratch, opts)
				run_targets(&p_int, push, LW, LH, ti[:], scratch, opts)

				testing.expect(t, slice.equal(slice.reinterpret([]u32, bj), slice.reinterpret([]u32, bi)))
				if !use_reg {
					for py in 0 ..< LH {
						for px in 0 ..< LW {
							in_rc := px >= rc.x && px < rc.x + rc.w && py >= rc.y && py < rc.y + rc.h
							got := bj[py * LW + px]
							if !in_rc {
								testing.expect_value(t, got, SENTINEL)
							}
						}
					}
					copy(full_j, bj)
					copy(full_i, bi)
				} else {
					for ry in 0 ..< rc.h {
						row_got := bj[ry * rc.w:(ry + 1) * rc.w]
						row_ref := full_j[(rc.y + ry) * LW + rc.x:][:rc.w]
						testing.expect(t, slice.equal(slice.reinterpret([]u32, row_got), slice.reinterpret([]u32, row_ref)))
					}
				}
			}
		}
	}
}

// The layer runner in the JIT against the interpreter, bit for bit, with
// sentinels around every target and in every RGBA8 row's padding: outputs of
// 1, 2 and 4 components, float and integer, at up to 4 of 5 locations, with
// nil targets and locations nothing writes; run_targets, run_f32, and run's
// RGBA8 at an odd stride; the whole layer, clipped and odd sub-regions, and
// region_targets; layers of 1x1, 3x5, 61x45 and 1280x720; discard; inputs
// from varyings (float and flat integer) or the layer's uv; and a sampler,
// through a counting callback whose calls must match or a bound image.
@(test)
test_runner_run_targets_and_shapes :: proc(t: ^testing.T) {
	srcs := [?]string {
		// 4, 1, 2 and 4 components at locations 0-3.
		`#version 310 es
precision highp float;
layout(location = 0) in vec2 vUV;
layout(location = 1) in vec3 vVar;
layout(location = 2) flat in ivec2 vId;
uniform vec2 uSpecial;
uniform sampler2D s0;
layout(location = 0) out vec4 o0;
layout(location = 1) out float o1;
layout(location = 2) out vec2 o2;
layout(location = 3) out vec4 o3;
void main() {
    int ix = int(gl_FragCoord.x);
    int iy = int(gl_FragCoord.y);
    if (((ix * 7 + iy * 3) % 11) == 0 || (ix >= 8 && ix < 16 && iy >= 4 && iy < 8)) {
        discard;
    }
    vec4 s = texture(s0, vUV * 3.0 + vVar.xy);
    float d = dFdx(vUV.x * vUV.y * 37.0) + dFdy(vVar.z);
    o0 = vec4(vUV, gl_FragCoord.xy * 0.0625) + s;
    o1 = d * 3.5 + float(vId.x - vId.y) + (gl_FrontFacing ? 0.5 : -0.5);
    o2 = vec2(vVar.x - vVar.y, gl_FragCoord.z + gl_FragCoord.w * float(iy));
    o3 = vec4(s.wzy * 2.0 - 0.5, (ix % 3) == 0 ? uSpecial.x : ((ix % 3) == 1 ? uSpecial.y : vVar.z * vUV.x));
}`,
		// Integer outputs at 0 and 1, a float at 3, none at 2.
		`#version 310 es
precision highp float;
layout(location = 0) in vec2 vUV;
layout(location = 2) flat in ivec2 vId;
layout(location = 0) out ivec2 i0;
layout(location = 1) out uvec4 u1;
layout(location = 3) out float f3;
void main() {
    int ix = int(gl_FragCoord.x);
    int iy = int(gl_FragCoord.y);
    if (((ix + iy * 5) % 7) == 3) {
        discard;
    }
    i0 = ivec2(ix - 30, iy * -3) + vId;
    u1 = uvec4(uint(ix) * 2654435761u, uint(iy), 0xFFFFFFFFu, uint(vUV.x * 255.0));
    f3 = vUV.y - 0.25;
}`,
		// One float, from the uv or a varying.
		`#version 310 es
precision highp float;
layout(location = 0) in vec2 vUV;
layout(location = 0) out float o;
void main() {
    if (int(gl_FragCoord.y) == 2 && int(gl_FragCoord.x) > 1) {
        discard;
    }
    o = gl_FragCoord.x * 0.01 - 0.2 + vUV.y;
}`,
		// 2 components at 0 and 4 at 2, no inputs but gl_FragCoord, no discard.
		`#version 310 es
precision highp float;
layout(location = 0) out vec2 a;
layout(location = 2) out vec4 b;
void main() {
    a = gl_FragCoord.yx * 0.5;
    b = vec4(gl_FragCoord.x * 0.002, 1.0 / gl_FragCoord.y, -2.0, 0.25);
}`,
	}
	Region :: struct {
		x, y, w, h: int,
	}
	Layer :: struct {
		w, h:    int,
		regions: []Region,
	}
	layers := [?]Layer {
		{1, 1, {{0, 0, 1, 1}}},
		{3, 5, {{1, 1, 1, 3}, {0, 1, 3, 3}, {1, 0, 2, 5}, {2, 4, 1, 1}, {-1, -2, 3, 4}}},
		{61, 45, {{3, 5, 37, 29}, {0, 0, 61, 45}, {1, 2, 1, 1}, {60, 44, 1, 1}, {0, 31, 61, 14}, {7, 0, 2, 45}, {-3, -1, 10, 9}, {55, 40, 20, 20}}},
		{1280, 720, {{0, 32, 1280, 32}, {5, 3, 1271, 701}}},
	}
	Locations :: bit_set[0 ..< 5]
	target_sets := [?]Locations{{0, 1, 2, 3}, {0}, {0, 1}, {0, 1, 2}, {1, 3}, {0, 2}, {0, 1, 2, 3, 4}, {}}
	SENTINEL :: [4]f32{-12345.0, 67890.0, -42.5, 999.25}
	PAD :: 5
	BYTE_SENTINEL :: u8(0xA5)

	img := make([][4]f32, 7 * 5, context.temp_allocator)
	for &tx, i in img {
		tx = {f32(i) * 0.03, f32(i % 7) * 0.2 - 0.3, f32(i / 7) * 0.25, 1.5 - f32(i) * 0.01}
	}
	imgs := [1]Channel_Image{channel_image(img, 7, 5)}
	scratch := [2]^Scratch{temp_scratch(), temp_scratch()}

	for src, si in srcs {
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
			continue
		}
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil
		progs := [2]^Program{&m.program, &p_int}
		block := alloc_block(max(m.block_size, 16))
		set_uniform(m, block, "uSpecial", {transmute(f32)u32(0x7fc0_0000), math.inf_f32(1)})

		for layer in layers {
			W, H := layer.w, layer.h
			big := W * H > 100_000
			varyings := [3]Varying {
				{a = {0.03125, -0.0625, 0, 0}, dx = {1.0 / f32(W), 0.0078125, 0, 0}, dy = {0.015625, 1.0 / f32(H), 0, 0}},
				{a = {0.25, -0.5, 1.25, 0}, dx = {0.03125, 0.015625, -0.0078125, 0}, dy = {-0.015625, 0.0625, 0.03125, 0}},
				{a = {3, -7, 0, 0}, dx = {1, 0.5, 0, 0}, dy = {0.25, -1, 0, 0}},
			}
			n_targets := 4 if big else 5
			bufs: [2][5][][4]f32
			for e in 0 ..< 2 {
				for k in 0 ..< n_targets {
					bufs[e][k] = make([][4]f32, W * H + 2 * PAD)
				}
			}
			stride := W * 4 + 3
			bytes := [2][]u8{make([]u8, H * stride + 2 * PAD), make([]u8, H * stride + 2 * PAD)}
			defer {
				for e in 0 ..< 2 {
					for k in 0 ..< n_targets {
						delete(bufs[e][k])
					}
					delete(bytes[e])
				}
			}

			for use_vars in ([2]bool{false, true}) {
				for use_img in ([2]bool{false, true}) {
					if big && (!use_vars || use_img) {
						continue
					}
					for ri in -1 ..< len(layer.regions) {
						rg := Region{} if ri < 0 else layer.regions[ri]
						inside := ri >= 0 && rg.x >= 0 && rg.y >= 0 && rg.x + rg.w <= W && rg.y + rg.h <= H
						for rt in ([2]bool{false, true}) {
							if rt && !inside {
								continue
							}
							n := rg.w * rg.h if rt else W * H
							for cfg in 0 ..< len(target_sets) + 2 {
								is_f32 := cfg == len(target_sets)
								is_rgba8 := cfg == len(target_sets) + 1
								if (is_rgba8 && rt) || (big && cfg != 0 && !is_rgba8) {
									continue
								}
								set := Locations{0} if is_f32 else (Locations{} if is_rgba8 else target_sets[cfg])
								nt := 2 if set == {} else 0
								for k in 0 ..< 5 {
									if k in set {
										nt = k + 1
									}
								}
								for e in 0 ..< 2 {
									base_opts := Run_Options {
										x              = rg.x,
										y              = rg.y,
										w              = rg.w,
										h              = rg.h,
										region_targets = rt,
										varyings       = varyings[:] if use_vars else nil,
									}
									fp: Fixed_Push
									push, opts := fixed_push(&fp, m, block, imgs[:] if use_img else nil, base_opts)
									targets: [5][][4]f32
									for k in 0 ..< 5 {
										if k in set {
											slice.fill(bufs[e][k][:n + 2 * PAD], SENTINEL)
											targets[k] = bufs[e][k][PAD:][:n]
										}
									}
									switch {
									case is_rgba8:
										slice.fill(bytes[e], BYTE_SENTINEL)
										run(progs[e], push, W, H, bytes[e][PAD:][:H * stride], stride, scratch[e], opts)
									case is_f32:
										run_f32(progs[e], push, W, H, targets[0], scratch[e], opts)
									case:
										run_targets(progs[e], push, W, H, targets[:nt], scratch[e], opts)
									}
								}
								what := fmt.tprintf("src %d layer %dx%d vars %v img %v region %v rt %v cfg %d", si, W, H, use_vars, use_img, rg, rt, cfg)
								if is_rgba8 {
									if !testing.expectf(t, slice.equal(bytes[0], bytes[1]), "%s: RGBA8 differs", what) {
										return
									}
									for i in 0 ..< PAD {
										if !testing.expectf(t, bytes[0][i] == BYTE_SENTINEL && bytes[0][len(bytes[0]) - 1 - i] == BYTE_SENTINEL, "%s: RGBA8 written outside", what) {
											return
										}
									}
									continue
								}
								for k in 0 ..< 5 {
									if k not_in set {
										continue
									}
									bj, bi := bufs[0][k][:n + 2 * PAD], bufs[1][k][:n + 2 * PAD]
									if !testing.expectf(t, slice.equal(slice.reinterpret([]u32, bj), slice.reinterpret([]u32, bi)), "%s: target %d differs", what, k) {
										return
									}
									for i in 0 ..< PAD {
										if !testing.expectf(t, bj[i] == SENTINEL && bj[n + PAD + i] == SENTINEL, "%s: target %d written outside", what, k) {
											return
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

@(test)
test_jit_dyn_slots_only :: proc(t: ^testing.T) {
	// Dynamic array indexing next to cached single-BB temporaries (both uniform
	// and lane-divergent indices, static write -> Load_Dyn in one BB, Store_Dyn ->
	// static/dynamic reads, and swizzled vec3 array reads).
	make_src :: proc(dynamic_idx: bool) -> string {
		idx_expr := "idx" if dynamic_idx else "1"
		return fmt.tprintf(`#version 310 es
precision highp float;
uniform int uBase;
out vec4 o;
void main() {{
    int px = int(gl_FragCoord.x);
    int py = int(gl_FragCoord.y);
    int idx = clamp((px + py + uBase) %% 3, 0, 2);
    int idx2 = clamp((px * 2 + uBase) %% 4, 0, 3);

    vec4 v = vec4(float(px) * 0.1 + 1.0, float(py) * 0.2 + 0.5, 0.75, 1.25);
    vec3 a[3];
    a[0] = v.xyz + vec3(1.0, 2.0, 3.0);
    a[1] = v.yzx * vec3(1.5, 0.5, 2.5);
    a[2] = v.zxy - vec3(0.25, 0.75, 1.25);

    // 24 vec4 ops (96 scalar writes) in the same BB as Load_Dyn: must stay in YMM cache,
    // while array a (9 slots) MUST flush to memory before Load_Dyn reads [rbx + (a+off)*32].
    vec4 t0 = v * 1.1 + 0.05;
    vec4 t1 = t0 * 0.9 + v;
    vec4 t2 = t1 * 1.05 - t0 * 0.25;
    vec4 t3 = t2 + t1 * 0.5;
    vec4 t4 = t3 * 0.8 + t0;
    vec4 t5 = t4 - t2 * 0.3;
    vec4 t6 = t5 * 1.2 + t3 * 0.1;
    vec4 t7 = t6 + t4 * 0.4;
    vec4 t8 = t7 * 0.75 + t5;
    vec4 t9 = t8 - t6 * 0.2 + t1;
    vec4 t10 = t9 * 1.15 + t7 * 0.3;
    vec4 t11 = t10 + t8 * 0.6 - t2 * 0.1;
    vec4 t12 = t11 * 0.95 + t9 * 0.2;
    vec4 t13 = t12 - t10 * 0.15 + t3 * 0.25;
    vec4 t14 = t13 * 1.05 + t11 * 0.35;
    vec4 t15 = t14 + t12 * 0.45 - t4 * 0.05;

    vec2 picked = a[%s].zy;

    float b[4];
    b[0] = 10.0;
    b[1] = 20.0;
    b[2] = 30.0;
    b[3] = 40.0;
    if (%s > 0) {{
        b[idx2] = t15.x + picked.x;
    }}
    vec3 a_all = a[0] + a[1] + a[2];
    float s = b[0] + b[2] + b[%s] + (a_all.x + a_all.y + a_all.z + b[1] + b[3] + float(idx ^ idx2)) * 0.01;
    o = t15 + vec4(picked, s, t0.w + t8.z);
}}`, idx_expr, "uBase + px" if dynamic_idx else "uBase", "idx2" if dynamic_idx else "1")
	}

	m_dyn, e1, ok1 := compile(make_src(true), {profile = .Glsl, stage = .Fragment})
	defer destroy(m_dyn)
	testing.expectf(t, ok1, "dyn compile failed:\n%s", format_errors(e1, context.temp_allocator))
	m_sta, e2, ok2 := compile(make_src(false), {profile = .Glsl, stage = .Fragment})
	defer destroy(m_sta)
	testing.expectf(t, ok2, "sta compile failed:\n%s", format_errors(e2, context.temp_allocator))
	if !ok1 || !ok2 {
		return
	}

	// Only `a` (9 slots) and `b` (4 slots) are dynamically indexed.
	dyn_total := i32(0)
	for ds in m_dyn.program.dyn_slots {
		dyn_total += ds.n
	}
	testing.expect_value(t, dyn_total, i32(13))

	when JIT_ENABLED {
		if jit_ready {
			// Reverting Item 1 marks all slots cross_bb and emits >600 B of extra [rbx] stores on t0..t15.
			testing.expectf(
				t,
				len(m_dyn.program.jit_mem) < len(m_sta.program.jit_mem) + 450,
				"expected cached temporaries alongside dynamic arrays: dyn=%d B vs static=%d B",
				len(m_dyn.program.jit_mem),
				len(m_sta.program.jit_mem),
			)
		}
	}

	p_int := m_dyn.program
	p_int.jit_body, p_int.jit_init = nil, nil
	scratch := temp_scratch()
	ublk := alloc_block(max(m_dyn.block_size, 16))
	for base_val in ([3]f32{0, 1, 2}) {
		set_uniform(m_dyn, ublk, "uBase", {base_val})
		oj: [32][4]f32
		oi: [32][4]f32
		run_f32(&m_dyn.program, ublk, 8, 4, oj[:], scratch)
		run_f32(&p_int, ublk, 8, 4, oi[:], scratch)
		testing.expect(t, slice.equal(slice.reinterpret([]u32, oj[:]), slice.reinterpret([]u32, oi[:])))
	}
}

@(private = "file")
jit_vec4_bits_eq :: proc(a, b: [4]f32) -> bool {
	return transmute([4]u32)a == transmute([4]u32)b
}

@(test)
test_jit_dst_reg_direct :: proc(t: ^testing.T) {
	// 1. Synthetic Program exercising dst == src aliasing (in-place Splat, scalar F_Mul k=1,
	//    in-place Gather reversal, Cross, Normalize, Select), dead dst, and cross_bb dst.
	consts := [8][2]u32 {
		{0, transmute(u32)f32(2.0)},
		{1, transmute(u32)f32(-3.0)},
		{2, transmute(u32)f32(5.0)},
		{3, transmute(u32)f32(0.5)},
		{8, transmute(u32)f32(1.25)},
		{9, transmute(u32)f32(2.5)},
		{10, transmute(u32)f32(-1.5)},
		{11, transmute(u32)f32(4.0)},
	}
	outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 12, n = 4, base = .Float}}
	code := [13]Instr {
		{op = .Mov, n = 1, dst = 4, a = 0},                       // slot 4 = 2.0 (cached)
		{op = .Splat, n = 4, dst = 4, a = 4},                     // in-place splat: slots 4..7 = (2,2,2,2)
		{op = .F_Add, n = 4, dst = 4, a = 4, b = 0},              // in-place vec add: (4, -1, 7, 2.5)
		{op = .F_Mul, n = 4, k = 1, dst = 4, a = 4, b = 8},       // scalar a aliases dst+0: 4.0 * (1.25, 2.5, -1.5, 4.0) = (5, 10, -6, 16)
		{op = .Gather, n = 4, dst = 4, a = 7, b = 6, c = 5, d = 4}, // in-place reverse swizzle: (16, -6, 10, 5)
		{op = .Cross, n = 3, dst = 4, a = 4, b = 8},              // in-place cross with (1.25, 2.5, -1.5)
		{op = .Normalize, n = 3, dst = 4, a = 4},                 // in-place normalize slots 4..6
		{op = .F_Add, n = 1, dst = 7, a = 7, b = 3},              // dead intra-BB write if overwritten next
		{op = .F_Mul, n = 1, dst = 7, a = 4, b = 2},              // overwrites dead slot 7, read below
		{op = .F_Lt, n = 1, dst = 16, a = 5, b = 0},              // bool in slot 16
		{op = .Select, n = 4, k = 1, dst = 4, a = 4, b = 8, c = 16}, // in-place scalar select
		{op = .F_Add, n = 4, dst = 12, a = 4, b = 8},             // cross_bb output dst dead after pc
		{op = .F_Sub, n = 1, dst = 17, a = 0, b = 1},             // dead non-cross_bb dst (unread)
	}
	p := Program {
		code      = code[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 18,
		num_masks = 2,
		stage     = .Fragment,
	}
	jit_compile(&p)
	defer jit_destroy(&p)

	oj1: [1][4]f32
	oi1: [1][4]f32
	run_f32(&p, nil, 1, 1, oj1[:], temp_scratch())
	run_f32_interp(&p, nil, 1, 1, oi1[:], temp_scratch(), {})
	testing.expectf(
		t,
		jit_vec4_bits_eq(oj1[0], oi1[0]),
		"bit mismatch: jit=%v (0x%08x) interp=%v (0x%08x)",
		oj1[0], transmute([4]u32)oj1[0],
		oi1[0], transmute([4]u32)oi1[0],
	)

	// 2. Relative two-program comparison: 32 alternating vec4 F_Add/F_Mul ops in cached
	//    BB-local slots 4..7 and 8..11 write directly into ymm8..15 (5 B per component,
	//    identical length to reg-to-reg Mov) without bouncing through scratch ymm0.
	outputs0 := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 0, n = 4, base = .Float}}
	consts2 := [8][2]u32 {
		{8, transmute(u32)f32(1.25)},
		{9, transmute(u32)f32(2.5)},
		{10, transmute(u32)f32(-1.5)},
		{11, transmute(u32)f32(4.0)},
		{12, transmute(u32)f32(2.0)},
		{13, transmute(u32)f32(-3.0)},
		{14, transmute(u32)f32(5.0)},
		{15, transmute(u32)f32(0.5)},
	}
	chain_alu: [35]Instr
	chain_mov: [35]Instr
	chain_alu[0] = {op = .Mov, n = 4, dst = 4, a = 12}
	chain_alu[1] = {op = .Mov, n = 4, dst = 8, a = 8}
	chain_mov[0] = {op = .Mov, n = 4, dst = 4, a = 12}
	chain_mov[1] = {op = .Mov, n = 4, dst = 8, a = 8}
	for i in 0 ..< 32 {
		if (i & 1) == 0 {
			chain_alu[2 + i] = {op = .F_Add, n = 4, dst = 4, a = 4, b = 8}
			chain_mov[2 + i] = {op = .Mov, n = 4, dst = 4, a = 8}
		} else {
			chain_alu[2 + i] = {op = .F_Mul, n = 4, dst = 8, a = 8, b = 4}
			chain_mov[2 + i] = {op = .Mov, n = 4, dst = 8, a = 4}
		}
	}
	chain_alu[34] = {op = .F_Add, n = 4, dst = 0, a = 4, b = 8}
	chain_mov[34] = {op = .F_Add, n = 4, dst = 0, a = 4, b = 8}

	p_cached := Program {
		code      = chain_alu[:],
		consts    = consts2[:],
		outputs   = outputs0[:],
		num_slots = 16,
		num_masks = 2,
		stage     = .Fragment,
	}
	jit_compile(&p_cached)
	defer jit_destroy(&p_cached)

	p_mov := Program {
		code      = chain_mov[:],
		consts    = consts2[:],
		outputs   = outputs0[:],
		num_slots = 16,
		num_masks = 2,
		stage     = .Fragment,
	}
	jit_compile(&p_mov)
	defer jit_destroy(&p_mov)

	when JIT_ENABLED {
		if jit_ready {
			// Direct-dst vaddps/vmulps (5 B) matches reg-to-reg vmovaps (5 B);
			// bouncing through ymm0 adds 128 vmovaps copies (+512 B).
			testing.expectf(
				t,
				len(p_cached.jit_mem) * 6 < len(p_mov.jit_mem) * 7,
				"expected direct-dst cached ALU chain to omit ymm0 bounces: alu=%d B vs mov=%d B",
				len(p_cached.jit_mem),
				len(p_mov.jit_mem),
			)
		}
	}
	oj2, oi2: [1][4]f32
	run_f32(&p_cached, nil, 1, 1, oj2[:], temp_scratch())
	run_f32_interp(&p_cached, nil, 1, 1, oi2[:], temp_scratch(), {})
	testing.expect(t, jit_vec4_bits_eq(oj2[0], oi2[0]))

	oj3, oi3: [1][4]f32
	run_f32(&p_mov, nil, 1, 1, oj3[:], temp_scratch())
	run_f32_interp(&p_mov, nil, 1, 1, oi3[:], temp_scratch(), {})
	testing.expect(t, jit_vec4_bits_eq(oj3[0], oi3[0]))
}

@(test)
test_jit_mask_restore_dead_kills :: proc(t: ^testing.T) {
	// 1. Relative two-program comparison: 20 Mask_Restore ops whose kill masks (2..4) have
	//    no writers prune to 0-byte no-ops vs the same sequence when 2..4 are written.
	consts := [1][2]u32{{0, transmute(u32)f32(1.0)}}
	outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 1, n = 4, base = .Float}}
	code_zero: [25]Instr
	code_zero[0] = {op = .Mask_Copy, dst = 5, a = MASK_EXEC}
	code_zero[1] = {op = .Mask_Clear, dst = 2}
	code_zero[2] = {op = .Mask_Clear, dst = 3}
	code_zero[3] = {op = .Mask_Clear, dst = 4}
	for i in 0 ..< 20 {
		code_zero[4 + i] = {op = .Mask_Restore, dst = 5, a = 5, b = 2, c = 3, d = 4}
	}
	code_zero[24] = {op = .Splat, n = 4, dst = 1, a = 0}

	code_live: [28]Instr
	for i in 0 ..< 25 {
		code_live[i] = code_zero[i]
	}
	code_live[25] = {op = .Mask_Copy, dst = 2, a = 5}
	code_live[26] = {op = .Mask_Copy, dst = 3, a = 5}
	code_live[27] = {op = .Mask_Copy, dst = 4, a = 5}

	p_zero := Program {
		code      = code_zero[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 5,
		num_masks = 6,
		stage     = .Fragment,
	}
	jit_compile(&p_zero)
	defer jit_destroy(&p_zero)

	p_live := Program {
		code      = code_live[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 5,
		num_masks = 6,
		stage     = .Fragment,
	}
	jit_compile(&p_live)
	defer jit_destroy(&p_live)

	when JIT_ENABLED {
		if jit_ready {
			testing.expectf(
				t,
				len(p_zero.jit_mem) * 2 < len(p_live.jit_mem),
				"expected dead-kill Mask_Restore pruning: dead=%d B vs live=%d B",
				len(p_zero.jit_mem),
				len(p_live.jit_mem),
			)
		}
	}

	// 2. Adversarial static-proof violation:
	//    - break and continue appear AFTER an inner if/else inside a loop (reaching the earlier
	//      Mask_Restore on the next iteration via the loop back-edge);
	//    - early return in an inlined helper precedes a subsequent if/else;
	//    - divergent discard precedes a subsequent if/else.
	src := `#version 310 es
precision highp float;
out vec4 o;

float helper_early(float x) {
	float v = 1.0;
	if (x > 5.0) {
		return 42.0;
	}
	if (x > 2.5) {
		v += 10.0;
	} else {
		v += 3.0;
	}
	return v;
}

void main() {
	float x = floor(gl_FragCoord.x);
	float y = floor(gl_FragCoord.y);
	float acc = helper_early(x);

	for (int i = 0; i < 6; i++) {
		// Earlier Mask_Restore in loop body: reached on iteration i+1 after break/continue below!
		if (x > float(i)) {
			acc += float(i + 1) * 2.0;
		} else {
			acc += 0.5;
		}
		if (i == 1 && int(x) == 2) {
			continue;
		}
		acc += 100.0;
		if (i == 2 && int(x) == 4) {
			break;
		}
		acc += 10.0;
	}

	if (int(y) == 1 && int(x) == 6) {
		discard;
	}
	if (y > 1.5) {
		acc += 7.0;
	} else {
		acc -= 3.0;
	}
	o = vec4(acc, x, y, 1.0);
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil

	W, H :: 8, 4
	oj: [W * H][4]f32
	oi: [W * H][4]f32
	for px in 0 ..< W * H {
		oj[px] = {-99, -99, -99, -99}
		oi[px] = {-99, -99, -99, -99}
	}
	run_f32(&m.program, nil, W, H, oj[:], temp_scratch())
	run_f32(&p_int, nil, W, H, oi[:], temp_scratch())
	for px in 0 ..< W * H {
		testing.expectf(t, oj[px] == oi[px], "px %d: jit=%v interp=%v", px, oj[px], oi[px])
	}
}

@(test)
test_jit_cmp_mask_cond_fusion :: proc(t: ^testing.T) {
	// 1. Fails if reverted: 16 comparisons fused into Mask_Cond (one per comparison VM_Op,
	//    testing both pc+1 and pc+2 with Mask_Copy, and both k=0 and k=1) vs unfused when
	//    the bool slot is also read later.
	cmp_ops := [16]VM_Op {
		.F_Lt, .F_Le, .F_Gt, .F_Ge, .F_Eq, .F_Ne,
		.I_Lt, .I_Le, .I_Gt, .I_Ge, .I_Eq, .I_Ne,
		.U_Lt, .U_Le, .U_Gt, .U_Ge,
	}
	consts := [4][2]u32 {
		{0, transmute(u32)f32(-2.0)}, // also 0xC0000000 (> 2^31 as u32, < 0 as i32)
		{1, transmute(u32)f32(3.0)},
		{2, 0x7FC0_0000},             // quiet NaN
		{3, transmute(u32)f32(1.0)},
	}
	outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float}}

	code_fused: [dynamic]Instr
	defer delete(code_fused)
	code_unfused: [dynamic]Instr
	defer delete(code_unfused)

	append(&code_fused, Instr{op = .Splat, n = 4, dst = 4, a = 3})
	append(&code_unfused, Instr{op = .Splat, n = 4, dst = 4, a = 3})
	// Cache slot 8 first, then overwrite slot 8 in-place on op 0 to test cached-cond invalidation.
	append(&code_fused, Instr{op = .Mov, n = 1, dst = 8, a = 0})
	append(&code_unfused, Instr{op = .Mov, n = 1, dst = 8, a = 0})

	for op, idx in cmp_ops {
		sa := i32(8) if idx == 0 else (i32(2) if idx == 5 else i32(0))
		sb := i32(1)
		cond_s := i32(8 + idx)
		k_mc := u8(idx & 1)
		append(&code_fused, Instr{op = op, n = 1, dst = cond_s, a = sa, b = sb})
		append(&code_unfused, Instr{op = op, n = 1, dst = cond_s, a = sa, b = sb})
		if (idx & 1) == 0 {
			append(&code_fused, Instr{op = .Mask_Copy, dst = 2, a = MASK_EXEC})
			append(&code_unfused, Instr{op = .Mask_Copy, dst = 2, a = MASK_EXEC})
		}
		src_m := i32(2) if (idx & 1) == 0 else i32(MASK_EXEC)
		append(&code_fused, Instr{op = .Mask_Cond, k = k_mc, dst = 3, a = src_m, b = cond_s})
		append(&code_unfused, Instr{op = .Mask_Cond, k = k_mc, dst = 3, a = src_m, b = cond_s})
		// Keep cond_s alive after Mask_Cond in code_unfused so fusion is illegal there.
		append(&code_unfused, Instr{op = .Bit_Or, n = 1, dst = 25, a = cond_s, b = cond_s})
	}
	append(&code_unfused, Instr{op = .I_To_F, n = 1, dst = 26, a = 25})

	p_fused := Program {
		code      = code_fused[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 28,
		num_masks = 4,
		stage     = .Fragment,
	}
	jit_compile(&p_fused)
	defer jit_destroy(&p_fused)

	p_unfused := Program {
		code      = code_unfused[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 28,
		num_masks = 4,
		stage     = .Fragment,
	}
	jit_compile(&p_unfused)
	defer jit_destroy(&p_unfused)

	when JIT_ENABLED {
		if jit_ready {
			// 16 extra Bit_Or + 1 I_To_F in p_unfused add ~85 B, while unfusing 16 cmp+Mask_Cond pairs adds ~350 B (>430 B diff).
			// Reverting Item 3b collapses the difference to ~85 B.
			testing.expectf(
				t,
				len(p_fused.jit_mem) + 260 < len(p_unfused.jit_mem),
				"expected fused cmp+Mask_Cond to shrink code: fused=%d B vs unfused=%d B",
				len(p_fused.jit_mem),
				len(p_unfused.jit_mem),
			)
		}
	}

	// 2. End-to-end GLSL test covering fused comparisons (float/NaN, signed int, unsigned >= 2^31)
	//    AND adversarial cases where the comparison bool is reused in the same BB or across BBs.
	src := `#version 310 es
precision highp float;
uniform float uZero;
out vec4 o;

void main() {
	float x = floor(gl_FragCoord.x) - 3.5;
	float y = floor(gl_FragCoord.y) - 1.5;
	int ix = int(floor(gl_FragCoord.x)) - 4;
	int iy = int(floor(gl_FragCoord.y)) - 2;
	uint ux = uint(int(floor(gl_FragCoord.x))) * 0x30000000u;
	uint uy = 0x80000000u;
	float nan_v = uZero / uZero;

	float acc = 0.0;
	// Fused float, NaN, signed int, unsigned int, and loop conditions:
	if (x < y)  { acc += 1.0; }
	if (x <= y) { acc += 2.0; }
	if (x > y)  { acc += 4.0; }
	if (x >= y) { acc += 8.0; }
	if (x == -0.5) { acc += 16.0; }
	if (nan_v != 1.0) { acc += 32.0; }
	if (nan_v < 1.0)  { acc += 1000.0; }
	if (ix < iy)  { acc += 64.0; }
	if (ix <= iy) { acc += 128.0; }
	if (ix > iy)  { acc += 256.0; }
	if (ix >= iy) { acc += 512.0; }
	if (ix == -1) { acc += 1024.0; }
	if (ix != -2) { acc += 2048.0; }
	if (ux < uy)  { acc += 0.25; }
	if (ux <= uy) { acc += 0.5; }
	if (ux > uy)  { acc += 0.125; }
	if (ux >= uy) { acc += 0.0625; }

	for (int k = 0; k < 4; k++) {
		if (k <= ix + 4) {
			acc += 3.0;
		}
	}

	// Adversarial 1: bool used by Mask_Cond AND converted to float after the branch (cross-BB).
	bool b_cross = (x < 0.0);
	if (b_cross) {
		acc += 5.0;
	}
	acc += float(b_cross) * 11.0;

	// Adversarial 2: bool used by two separate Mask_Conds across BBs.
	bool b_twice = (ux >= uy);
	if (b_twice) {
		acc += 7.0;
	}
	if (b_twice) {
		acc += 13.0;
	}

	// Adversarial 3: bool read in the same BB before Mask_Cond via Select.
	bool b_same = (ix != 0);
	float sel = b_same ? 17.0 : 19.0;
	if (b_same) {
		acc += sel;
	}

	o = vec4(acc, sel, float(b_cross), float(b_twice));
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil
	ublk := alloc_block(max(m.block_size, 16))
	set_uniform(m, ublk, "uZero", {0.0})

	W, H :: 8, 4
	oj: [W * H][4]f32
	oi: [W * H][4]f32
	run_f32_fixed(m, ublk, W, H, oj[:], nil)
	run_f32_interp_fixed(m, ublk, W, H, oi[:], nil)
	for px in 0 ..< W * H {
		testing.expectf(t, oj[px] == oi[px], "px %d: jit=%v interp=%v", px, oj[px], oi[px])
	}
}

@(test)
test_jit_mask_eq_exec :: proc(t: ^testing.T) {
	// 1. Relative two-program comparison: within a single BB, copying/testing a mask known
	//    equal to MASK_EXEC (r13d) avoids memory reloads vs copying from an unrelated mask.
	consts := [3][2]u32 {
		{0, 1},
		{1, 0},
		{2, transmute(u32)f32(3.0)},
	}
	outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float}}
	code_opt: [dynamic]Instr
	defer delete(code_opt)
	code_noopt: [dynamic]Instr
	defer delete(code_noopt)

	append(&code_opt, Instr{op = .Mask_Copy, dst = 4, a = MASK_EXEC})
	append(&code_opt, Instr{op = .Jump, a = 2})
	append(&code_noopt, Instr{op = .Mask_Copy, dst = 4, a = MASK_EXEC})
	append(&code_noopt, Instr{op = .Jump, a = 2}) // BB boundary clears mask_eq_gen[4]
	for _ in 0 ..< 20 {
		append(&code_opt, Instr{op = .Mask_Copy, dst = 2, a = MASK_EXEC})
		append(&code_opt, Instr{op = .Mask_Copy, dst = MASK_EXEC, a = 2}) // 0-byte no-op when m2 == r13d
		append(&code_opt, Instr{op = .Mask_Cond, dst = 3, a = 2, b = 0})
		append(&code_opt, Instr{op = .Mask_Copy, dst = MASK_EXEC, a = 2}) // 0-byte no-op when m2 == r13d

		append(&code_noopt, Instr{op = .Mask_Copy, dst = 2, a = 4})       // m2 loaded from m4 != r13d
		append(&code_noopt, Instr{op = .Mask_Copy, dst = MASK_EXEC, a = 2})
		append(&code_noopt, Instr{op = .Mask_Cond, dst = 3, a = 2, b = 0})
		append(&code_noopt, Instr{op = .Mask_Copy, dst = MASK_EXEC, a = 2})
	}
	append(&code_opt, Instr{op = .Splat, n = 4, dst = 4, a = 2})
	append(&code_noopt, Instr{op = .Splat, n = 4, dst = 4, a = 2})

	p_opt := Program {
		code      = code_opt[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 8,
		num_masks = 5,
		stage     = .Fragment,
	}
	jit_compile(&p_opt)
	defer jit_destroy(&p_opt)

	p_noopt := Program {
		code      = code_noopt[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 8,
		num_masks = 5,
		stage     = .Fragment,
	}
	jit_compile(&p_noopt)
	defer jit_destroy(&p_noopt)

	when JIT_X64 { // x86's code shape
		if jit_ready {
			testing.expectf(
				t,
				len(p_opt.jit_mem) * 6 < len(p_noopt.jit_mem) * 5,
				"expected r13d mask reuse to shrink emission: opt=%d B vs noopt=%d B",
				len(p_opt.jit_mem),
				len(p_noopt.jit_mem),
			)
		}
	}

	// 2. Adversarial intra-BB invalidation:
	//    a) Mask_Cond(MASK_EXEC, ...) narrows r13d -> saved m2 no longer equals r13d;
	//    b) Mask_Clear(3) clears m3 -> m3 no longer equals r13d;
	//    c) Mask_Or(dst = 2, ...) widens m2 after m2 == r13d -> MUST invalidate m2 == r13d;
	//    d) emit_copy_mask's else branch (Mask_Copy(dst = 3, a = 2) when m2 != r13d, even
	//       if m3 previously equalled r13d) MUST set mask_eq_gen[3] = 0, never exec_gen.
	adv_consts := [5][2]u32 {
		{0, 0},
		{1, transmute(u32)f32(7.0)},
		{2, transmute(u32)f32(99.0)},
		{3, transmute(u32)f32(42.0)},
		{4, transmute(u32)f32(77.0)},
	}
	outputs2 := [2]Program_Var {
		{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float},
		{kind = .Stage_Out, location = 1, slot = 16, n = 4, base = .Float},
	}
	adv_code_full := [?]Instr {
		{op = .Splat, n = 4, dst = 8, a = 2},                     // slots 8..11 = 99.0
		{op = .Splat, n = 4, dst = 12, a = 3},                    // slots 12..15 = 42.0
		{op = .Splat, n = 4, dst = 20, a = 4},                    // slots 20..23 = 77.0
		{op = .Splat, n = 4, dst = 4, a = 1},                     // o0 = 7.0
		{op = .Splat, n = 4, dst = 16, a = 1},                    // o1 = 7.0
		// (a) & (b): Mask_Cond narrowing MASK_EXEC + Mask_Clear invalidating dst
		{op = .Mask_Copy, dst = 2, a = MASK_EXEC},                // m2 = 0xFF (equals r13d)
		{op = .Mask_Cond, dst = MASK_EXEC, a = 2, b = 0},         // r13d = 0 (invalidates m2 == r13d)
		{op = .Store_Zero, n = 4, dst = 4},                       // masked out (r13d == 0)
		{op = .Mask_Copy, dst = MASK_EXEC, a = 2},                // MUST reload m2 (= 0xFF) into r13d
		{op = .Store, n = 4, dst = 4, a = 8},                     // o0 = 99.0
		{op = .Mask_Copy, dst = 3, a = MASK_EXEC},                // m3 = 0xFF (equals r13d)
		{op = .Mask_Clear, dst = 3},                              // m3 = 0 (invalidates m3 == r13d)
		{op = .Mask_Copy, dst = MASK_EXEC, a = 3},                // MUST reload m3 (= 0) into r13d
		{op = .Store_Zero, n = 4, dst = 4},                       // MUST be masked out (r13d == 0)
		// (c): Mask_Or MUST invalidate dst when dst previously equalled r13d!
		//      Right here r13d == 0 and m2 == 0xFF.
		{op = .Mask_Copy, dst = 5, a = MASK_EXEC},                // m5 = 0 (equals r13d == 0)
		{op = .Mask_Or, dst = 5, a = 5, b = 2},                   // m5 = 0 | 0xFF = 0xFF (MUST clear mask_eq_gen[5]!)
		{op = .Mask_Copy, dst = MASK_EXEC, a = 5},                // MUST reload m5 (= 0xFF) into r13d!
		{op = .Store, n = 4, dst = 4, a = 12},                    // o0 = 42.0 (stays 99.0 if Mask_Or kept mask_eq_gen[5])
		// (d): emit_copy_mask else-branch MUST set mask_eq_gen[dst] = 0 (NOT exec_gen)!
		{op = .Mask_Copy, dst = 2, a = MASK_EXEC},                // m2 = 0xFF
		{op = .Mask_Cond, dst = MASK_EXEC, a = 2, b = 0},         // r13d = 0, so m2 (0xFF) != r13d (0)
		{op = .Mask_Copy, dst = 3, a = MASK_EXEC},                // m3 = 0 (pre-equals r13d == 0)
		{op = .Mask_Copy, dst = 3, a = 2},                        // else-branch: m3 = m2 (0xFF); MUST set mask_eq_gen[3] = 0!
		{op = .Mask_Copy, dst = MASK_EXEC, a = 3},                // MUST reload m3 (= 0xFF) into r13d!
		{op = .Store, n = 4, dst = 16, a = 20},                   // o1 = 77.0 (stays 7.0 if else-branch claimed m3 == r13d)
	}
	p_adv := Program {
		code      = adv_code_full[:],
		consts    = adv_consts[:],
		outputs   = outputs2[:],
		num_slots = 24,
		num_masks = 6,
		stage     = .Fragment,
	}
	jit_compile(&p_adv)
	defer jit_destroy(&p_adv)

	tj0, tj1, ti0, ti1: [1][4]f32
	tjs := [2][][4]f32{tj0[:], tj1[:]}
	tis := [2][][4]f32{ti0[:], ti1[:]}
	run_targets(&p_adv, nil, 1, 1, tjs[:], temp_scratch())
	p_adv_int := p_adv
	p_adv_int.jit_body, p_adv_int.jit_init = nil, nil
	run_targets(&p_adv_int, nil, 1, 1, tis[:], temp_scratch())
	testing.expect_value(t, tj0[0], [4]f32{42, 42, 42, 42})
	testing.expect_value(t, tj1[0], [4]f32{77, 77, 77, 77})
	testing.expect(t, jit_vec4_bits_eq(tj0[0], ti0[0]))
	testing.expect(t, jit_vec4_bits_eq(tj1[0], ti1[0]))

	// 3. End-to-end GLSL nested if/else, short-circuit && / ||, and switch.
	src := `#version 310 es
precision highp float;
out vec4 o;
void main() {
	int x = int(floor(gl_FragCoord.x));
	int y = int(floor(gl_FragCoord.y));
	float v = 1.0;
	if ((x > 1 && y < 3) || x == 6) {
		if (x < 4) {
			v += 10.0;
		} else {
			v += 20.0;
		}
	} else {
		v += 5.0;
	}
	switch (x & 3) {
	case 0: v += 100.0; break;
	case 1: v += 200.0;
	case 2: v += 300.0; break;
	default: v += 400.0; break;
	}
	o = vec4(v, float(x), float(y), 1.0);
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil
	oj: [32][4]f32
	oi: [32][4]f32
	run_f32(&m.program, nil, 8, 4, oj[:], temp_scratch())
	run_f32(&p_int, nil, 8, 4, oi[:], temp_scratch())
	for px in 0 ..< 32 {
		testing.expectf(t, jit_vec4_bits_eq(oj[px], oi[px]), "px %d: jit=%v interp=%v", px, oj[px], oi[px])
	}
}

@(test)
test_jit_store_exec_ymask_cache :: proc(t: ^testing.T) {
	// 1. Fails if reverted: after a narrowing Mask_Cond (so MASK_EXEC is not entry mask),
	//    24 Store / Store_Zero ops interleaved with F_Mul(k=2) in one BB share a single
	//    expanded exec YMM mask instead of emitting 24 vpmovsxbd loads (+138 B).
	consts := [3][2]u32 {
		{0, 1},
		{1, transmute(u32)f32(1.5)},
		{2, transmute(u32)f32(2.0)},
	}
	outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float}}
	code_cached: [dynamic]Instr
	defer delete(code_cached)
	code_reexp: [dynamic]Instr
	defer delete(code_reexp)

	append(&code_cached, Instr{op = .Splat, n = 4, dst = 4, a = 1})
	append(&code_cached, Instr{op = .Mask_Cond, dst = MASK_EXEC, a = MASK_EXEC, b = 0})
	append(&code_reexp, Instr{op = .Splat, n = 4, dst = 4, a = 1})
	append(&code_reexp, Instr{op = .Mask_Cond, dst = MASK_EXEC, a = MASK_EXEC, b = 0})

	for i in 0 ..< 24 {
		append(&code_cached, Instr{op = .F_Mul, n = 4, k = 2, dst = 8, a = 4, b = 2})
		append(&code_reexp, Instr{op = .F_Mul, n = 4, k = 2, dst = 8, a = 4, b = 2})
		// In code_reexp, touch MASK_EXEC with Mask_Or(0, 0, 0) (7 B) to force re-expansion (+6 B).
		append(&code_reexp, Instr{op = .Mask_Or, dst = MASK_EXEC, a = MASK_EXEC, b = MASK_EXEC})
		if (i & 3) == 3 {
			append(&code_cached, Instr{op = .Store_Zero, n = 1, dst = 7})
			append(&code_reexp, Instr{op = .Store_Zero, n = 1, dst = 7})
		} else {
			append(&code_cached, Instr{op = .Store, n = 4, dst = 4, a = 8})
			append(&code_reexp, Instr{op = .Store, n = 4, dst = 4, a = 8})
		}
	}

	p_cached := Program {
		code      = code_cached[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 12,
		num_masks = 2,
		stage     = .Fragment,
	}
	jit_compile(&p_cached)
	defer jit_destroy(&p_cached)

	p_reexp := Program {
		code      = code_reexp[:],
		consts    = consts[:],
		outputs   = outputs[:],
		num_slots = 12,
		num_masks = 2,
		stage     = .Fragment,
	}
	jit_compile(&p_reexp)
	defer jit_destroy(&p_reexp)

	when JIT_ENABLED {
		if jit_ready {
			// 24 Mask_Or(0,0,0) alone is 24 * 10 = 240 B; with 23 saved vpmovsxbd (23 * 6 = 138 B),
			// p_reexp - p_cached is ~378 B. Reverting Item 4a shrinks the gap to 240 B (< 290 B).
			testing.expectf(
				t,
				len(p_cached.jit_mem) + 300 < len(p_reexp.jit_mem),
				"expected cached exec ymask across BB stores: cached=%d B vs reexp=%d B",
				len(p_cached.jit_mem),
				len(p_reexp.jit_mem),
			)
		}
	}

	// 2. Adversarial clobber & MASK_EXEC update test under divergent lanes:
	//    Interleave Store / Store_Zero inside a divergent branch with Cross, integer division,
	//    Load_Buf, dynamic array Load_Dyn, scalar-RHS F_Mul(k=2), and nested narrowing branches.
	src := `#version 310 es
precision highp float;
push P { readonly float* data; } buf;
out vec4 o;
void main() {
	int ix = int(floor(gl_FragCoord.x));
	int iy = int(floor(gl_FragCoord.y));
	vec4 acc = vec4(1.0, 2.0, 3.0, 4.0);
	float arr[3];
	arr[0] = 0.5;
	arr[1] = 1.5;
	arr[2] = 2.5;
	if ((ix + iy) % 2 == 0) {
		acc += vec4(10.0);
		vec3 cr = cross(acc.xyz, vec3(float(ix), float(iy), 1.5));
		acc.xyz += cr * 0.25;                   // Store after Cross (clobbers ymm7) + F_Mul(k=2)
		int q = (ix * 7 + 3) / max(iy + 1, 1);  // I_Div (clobbers ymm7)
		acc.w += float(q);                      // Store after I_Div
		float bv = buf.data[uint(ix & 3)];      // Load_Buf (clobbers ymm7)
		acc.x += bv;                            // Store after Load_Buf
		float dv = arr[clamp(ix % 3, 0, 2)];    // Load_Dyn (clobbers ymm7)
		acc.y += dv;                            // Store after Load_Dyn
		if (ix > 3) {
			acc.z = 0.0;                        // Narrowed MASK_EXEC in nested branch
		}
		acc.w += 5.0;                           // Restored MASK_EXEC
	}
	o = acc;
}
`
	m2, errs2, ok2 := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m2)
	testing.expectf(t, ok2, "compile failed:\n%s", format_errors(errs2, context.temp_allocator))
	if !ok2 {
		return
	}
	p_int2 := m2.program
	p_int2.jit_body, p_int2.jit_init = nil, nil
	bwords := [4]u32 {
		transmute(u32)f32(11.0),
		transmute(u32)f32(22.0),
		transmute(u32)f32(33.0),
		transmute(u32)f32(44.0),
	}
	bptr, bsp := span_of(bwords[:])
	opts := Run_Options{spans = {bsp}}
	oj2: [32][4]f32
	oi2: [32][4]f32
	run_f32(&m2.program, mem.ptr_to_bytes(&bptr), 8, 4, oj2[:], temp_scratch(), opts)
	run_f32(&p_int2, mem.ptr_to_bytes(&bptr), 8, 4, oi2[:], temp_scratch(), opts)
	for px in 0 ..< 32 {
		testing.expectf(t, jit_vec4_bits_eq(oj2[px], oi2[px]), "px %d: jit=%v interp=%v", px, oj2[px], oi2[px])
	}

	// 3. Texture / Texture_Bias / Texel_Fetch MUST invalidate exec_ymask_valid:
	//    Inside a divergent branch, Store(n=9) populates ymm7 (exec_ymask_valid = true);
	//    bound texture gather stubs zero ymm7 and unbound callbacks clobber ymm7;
	//    a subsequent Store(n=9) in the same BB MUST re-expand ymm7.
	{
		src_tex := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform sampler2D s2;
out vec4 o;
void main() {
	int ix = int(floor(gl_FragCoord.x));
	int iy = int(floor(gl_FragCoord.y));
	vec2 uv = (gl_FragCoord.xy + vec2(0.25)) * 0.25;
	mat3 m0 = mat3(9.0);
	mat3 m1 = mat3(8.0);
	mat3 m2 = mat3(7.0);
	if (((ix + iy) & 1) == 0) {
		m0 = mat3(2.0);
		vec4 t0 = texture(s0, uv);
		m0 = mat3(t0.x + 1.0);
		vec4 t1 = textureLod(s1, uv, 0.0);
		m1 = mat3(t1.y + 2.0);
		vec4 t2 = texelFetch(s2, ivec2(ix & 3, iy & 3), 0);
		m2 = mat3(t2.z + 3.0);
	}
	o = vec4(m0[0][0], m1[1][1], m2[2][2], m0[2][2] + m1[0][0] + m2[0][0]);
}
`
		mt, et, okt := compile(src_tex, {profile = .Glsl, stage = .Fragment})
		defer destroy(mt)
		testing.expectf(t, okt, "src_tex compile failed:\n%s", format_errors(et, context.temp_allocator))
		if !okt {
			return
		}
		tdata: [16 * 4]f32
		for i in 0 ..< 16 {
			tdata[i * 4 + 0] = f32(i + 1) * 0.5
			tdata[i * 4 + 1] = f32(i + 2) * 0.25
			tdata[i * 4 + 2] = f32(i + 3) * 0.75
			tdata[i * 4 + 3] = 1.0
		}
		imgs_bound := [3]Channel_Image {
			{data = tdata[:], width = 4, height = 4, components = 4, filter = .Linear},
			{data = tdata[:], width = 4, height = 4, components = 4, filter = .Nearest},
			{data = tdata[:], width = 4, height = 4, components = 4, filter = .Nearest},
		}
		for texs, ti in ([2][]Channel_Image{imgs_bound[:], nil}) {
			ojt, oit: [32][4]f32
			run_f32_fixed(mt, nil, 8, 4, ojt[:], texs)
			run_f32_interp_fixed(mt, nil, 8, 4, oit[:], texs)
			for px in 0 ..< 32 {
				testing.expectf(t, jit_vec4_bits_eq(ojt[px], oit[px]), "tex case %d px %d: jit=%v interp=%v", ti, px, ojt[px], oit[px])
			}
		}
	}

	// 4. cache_reset MUST clear exec_ymask_valid across basic-block boundaries and helper splits:
	//    (a) 3-BB CFG where BB 0 narrows r13d, zeroes ymm7 via Cross, and jumps over BB 1
	//        (whose Store(n=8) sets exec_ymask_valid = true) directly to BB 2's Store(n=8);
	//    (b) GLSL divergent branch with helper `atan(y, x)` splitting the BB between two mat3 stores.
	{
		consts_bb := [5][2]u32 {
			{4, transmute(u32)f32(4.0)},
			{5, transmute(u32)f32(0.0)},
			{6, transmute(u32)f32(9.0)},
			{7, transmute(u32)f32(11.0)},
			{24, transmute(u32)f32(33.0)},
		}
		inputs_bb := [1]Program_Var{{kind = .Frag_Coord, slot = 0, n = 4, base = .Float}}
		outputs_bb := [2]Program_Var {
			{kind = .Stage_Out, location = 0, slot = 8, n = 4, base = .Float},
			{kind = .Stage_Out, location = 1, slot = 12, n = 4, base = .Float},
		}
		code_bb := [?]Instr {
			// BB 0: init dst 8..15 = 9.0, src_a 16..23 = 11.0, src_b 25..32 = 33.0, zero 33..35 = 0.0
			{op = .Splat, n = 8, dst = 8, a = 6},
			{op = .Splat, n = 8, dst = 16, a = 7},
			{op = .Splat, n = 8, dst = 25, a = 24},
			{op = .Splat, n = 3, dst = 33, a = 5},
			{op = .F_Lt, n = 1, dst = 36, a = 0, b = 4},              // Frag_Coord.x < 4.0 (lanes 0..3)
			{op = .Mask_Cond, dst = MASK_EXEC, a = MASK_EXEC, b = 36},
			{op = .Cross, n = 3, dst = 37, a = 33, b = 33},           // zeroes ymm7!
			{op = .Jump, a = 9},                                      // jump to BB 2 (pc 9)
			// BB 1 (pc 8): sets exec_ymask_valid = true at end of BB 1!
			{op = .Store, n = 8, dst = 8, a = 16},
			// BB 2 (pc 9): jump target -> cache_reset MUST clear exec_ymask_valid!
			{op = .Store, n = 8, dst = 8, a = 25},
		}
		p_bb := Program {
			stage     = .Fragment,
			num_slots = 40,
			num_masks = 2,
			consts    = consts_bb[:],
			inputs    = inputs_bb[:],
			outputs   = outputs_bb[:],
			code      = code_bb[:],
		}
		jit_compile(&p_bb)
		defer jit_destroy(&p_bb)
		p_bb_int := p_bb
		p_bb_int.jit_body, p_bb_int.jit_init = nil, nil
		bj0, bj1, bi0, bi1: [8][4]f32
		tjb := [2][][4]f32{bj0[:], bj1[:]}
		tib := [2][][4]f32{bi0[:], bi1[:]}
		run_targets(&p_bb, nil, 8, 1, tjb[:], temp_scratch())
		run_targets(&p_bb_int, nil, 8, 1, tib[:], temp_scratch())
		for px in 0 ..< 8 {
			testing.expectf(t, jit_vec4_bits_eq(bj0[px], bi0[px]), "bb-reset t0 px %d: jit=%v interp=%v", px, bj0[px], bi0[px])
			testing.expectf(t, jit_vec4_bits_eq(bj1[px], bi1[px]), "bb-reset t1 px %d: jit=%v interp=%v", px, bj1[px], bi1[px])
		}

		src_hlp := `#version 310 es
precision highp float;
out vec4 o;
void main() {
	int ix = int(floor(gl_FragCoord.x));
	mat3 m = mat3(9.0);
	if ((ix & 1) == 0) {
		m = mat3(2.0);
		float a = atan(float(ix) + 1.0, 2.0);
		m = mat3(a + 3.0);
	}
	o = vec4(m[0][0], m[1][1], m[2][2], 1.0);
}
`
		mh, eh, okh := compile(src_hlp, {profile = .Glsl, stage = .Fragment})
		defer destroy(mh)
		testing.expectf(t, okh, "src_hlp compile failed:\n%s", format_errors(eh, context.temp_allocator))
		if okh {
			ojh, oih: [32][4]f32
			run_f32(&mh.program, nil, 8, 4, ojh[:], temp_scratch())
			run_f32_interp(&mh.program, nil, 8, 4, oih[:], temp_scratch(), {})
			for px in 0 ..< 32 {
				testing.expectf(t, jit_vec4_bits_eq(ojh[px], oih[px]), "hlp-reset px %d: jit=%v interp=%v", px, ojh[px], oih[px])
			}
		}
	}
}

@(test)
test_jit_entry_unmasked_stores :: proc(t: ^testing.T) {
	// 1. Static codegen check: entry Store_Zero / Store before any jump target or
	//    MASK_EXEC write omit masked blends (vpandn / vpblendvb + old-value loads).
	{
		inputs := [2]Program_Var {
			{kind = .Stage_In, location = 0, slot = 0, n = 4, base = .Float},
			{kind = .Stage_In, location = 1, slot = 12, n = 1, base = .Float},
		}
		outputs := [2]Program_Var {
			{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float},
			{kind = .Stage_Out, location = 1, slot = 8, n = 4, base = .Float},
		}
		code_entry := [2]Instr {
			{op = .Store_Zero, n = 4, dst = 4},
			{op = .Store, n = 4, dst = 8, a = 0},
		}
		code_narrow := [3]Instr {
			{op = .Mask_Cond, k = 0, dst = MASK_EXEC, a = MASK_EXEC, b = 12},
			{op = .Store_Zero, n = 4, dst = 4},
			{op = .Store, n = 4, dst = 8, a = 0},
		}
		p_entry := Program {
			stage     = .Fragment,
			num_slots = 16,
			num_masks = 2,
			inputs    = inputs[:],
			outputs   = outputs[:],
			code      = code_entry[:],
		}
		jit_compile(&p_entry)
		defer jit_destroy(&p_entry)

		p_narrow := Program {
			stage     = .Fragment,
			num_slots = 16,
			num_masks = 2,
			inputs    = inputs[:],
			outputs   = outputs[:],
			code      = code_narrow[:],
		}
		jit_compile(&p_narrow)
		defer jit_destroy(&p_narrow)

		when JIT_ENABLED {
			if jit_ready {
				// Mask_Cond itself is <= 24 B; the 8 masked stores (4 vpandn + 4 vpblendvb + 8 old loads + ensure_exec_ymask)
				// add > 70 B on top of that. Fails if 4b is reverted!
				testing.expectf(
					t,
					len(p_entry.jit_mem) + 60 < len(p_narrow.jit_mem),
					"expected unmasked entry stores to be >60 B smaller: entry=%d B vs narrowed=%d B",
					len(p_entry.jit_mem),
					len(p_narrow.jit_mem),
				)
			}
		}
	}

	// 2. Adversarial proof-failure case A: pc == 0 is a backward jump target!
	//    Textually there is no write to MASK_EXEC before pc 0, yet iteration 2 enters pc 0
	//    with narrowed MASK_EXEC, so Store and Store_Zero at pc 0..1 MUST remain masked.
	{
		code := [?]Instr {
			// pc 0: backward loop header! Must NOT use unmasked Store/Store_Zero!
			{op = .Store, n = 1, dst = 2, a = 1},
			{op = .Store_Zero, n = 1, dst = 3},
			// pc 2: increment iter counter (slot 1 += slot 4 (1.0))
			{op = .F_Add, n = 1, dst = 1, a = 1, b = 4},
			// pc 3..4: keep only lanes where slot 1 < slot 0 (per-lane trip limit)
			{op = .F_Lt, n = 1, dst = 5, a = 1, b = 0},
			{op = .Mask_Cond, k = 0, dst = MASK_EXEC, a = MASK_EXEC, b = 5},
			// Restore slot 3 to slot 1 on still-active lanes so dropped lanes keep 0.0 from iter 1
			// while if pc 0..1 were unmasked on iter 2, slot 2/3 on dropped lanes would be clobbered!
			{op = .Store, n = 1, dst = 3, a = 1},
			{op = .Jump_If_None, dst = MASK_EXEC, a = 8},
			{op = .Jump, a = 0},
		}
		consts := [?][2]u32{
			{1, transmute(u32)f32(0.0)},
			{4, transmute(u32)f32(1.0)},
		}
		inputs := [?]Program_Var{{kind = .Frag_Coord, slot = 0, n = 4, base = .Float}}
		outputs := [?]Program_Var{{kind = .Stage_Out, location = 0, slot = 2, n = 2, base = .Float}}
		p := Program {
			stage     = .Fragment,
			num_slots = 8,
			num_masks = 2,
			consts    = consts[:],
			inputs    = inputs[:],
			outputs   = outputs[:],
			code      = code[:],
		}
		jit_compile(&p)
		defer jit_destroy(&p)
		p_int := p
		p_int.jit_body, p_int.jit_init = nil, nil
		oj, oi: [16][4]f32
		run_f32(&p, nil, 4, 4, oj[:], temp_scratch())
		run_f32(&p_int, nil, 4, 4, oi[:], temp_scratch())
		for px in 0 ..< 16 {
			testing.expectf(t, oj[px] == oi[px], "pc0-loop px %d: jit=%v interp=%v", px, oj[px], oi[px])
		}
	}

	// 3. Adversarial proof-failure case B + partial-lane entry batches (quads=3 with helpers,
	//    dFdx/dFdy, 2 targets, plus 5x3 run_f32): entry Store_Zero/Store followed by narrowing branch.
	{
		src := `#version 310 es
precision highp float;
in float v;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
	vec4 a = vec4(0.0);                       // entry Store_Zero
	vec4 b = vec4(v, v * 2.0, 3.0, 1.0);      // entry Store
	float dx = dFdx(b.x);
	float dy = dFdy(b.y);
	if (gl_FragCoord.x > 2.0) {               // narrows MASK_EXEC: subsequent stores MUST be masked
		a = vec4(10.0, 20.0, dx, dy);
		b.zw = vec2(0.0);                     // Store_Zero / Store under narrowed MASK_EXEC
	}
	o0 = a + vec4(dx, dy, 0.0, 1.0);
	o1 = b;
}
`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
		if !ok {
			return
		}
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil

		origin := [3][2]i32{{0, 0}, {2, 0}, {4, 2}}
		helpers := [3]Quad_Lanes{{2}, {}, {1, 3}}
		vx: [12]f32
		for i in 0 ..< 12 {
			vx[i] = f32(i) * 0.75 + 1.0
		}
		SENT := [4]f32{-777.0, -888.0, -999.0, -111.0}
		bj, bi: [2][12][4]f32
		sh_j, sh_i: [3]Quad_Lanes
		for p in 0 ..< 12 {
			bj[0][p], bj[1][p] = SENT, SENT
			bi[0][p], bi[1][p] = SENT, SENT
		}
		tj := [2][][4]f32{bj[0][:], bj[1][:]}
		ti := [2][][4]f32{bi[0][:], bi[1][:]}
		quads := Fragment_Quads{count = 3, origin = origin[:], helpers = helpers[:], varyings = vx[:]}
		run_fragment(&m.program, nil, quads, tj[:], sh_j[:], temp_scratch())
		run_fragment(&p_int, nil, quads, ti[:], sh_i[:], temp_scratch())
		testing.expect(t, slice.equal(sh_j[:], sh_i[:]))
		for p in 0 ..< 12 {
			testing.expectf(t, bj[0][p] == bi[0][p], "t0 px %d: jit=%v interp=%v", p, bj[0][p], bi[0][p])
			testing.expectf(t, bj[1][p] == bi[1][p], "t1 px %d: jit=%v interp=%v", p, bj[1][p], bi[1][p])
		}
	}
}

@(test)
test_jit_store_runtime_all_lanes :: proc(t: ^testing.T) {
	// 1. All-lanes (r13d == 0xFF) vs partial-lanes (0x0F odd quad / divergent) Store & Store_Zero.
	src := `#version 310 es
precision highp float;
uniform int u_mode;
out vec4 o;
void main() {
	vec4 acc = vec4(1.0, 2.0, 3.0, 4.0);
	int ix = int(floor(gl_FragCoord.x));
	int iy = int(floor(gl_FragCoord.y));
	bool take = (u_mode == 0) ? (ix >= 0) : (((ix + iy) & 1) == 0);
	if (take) {
		acc = vec4(0.0); // non-entry Store_Zero
		for (int k = 0; k < 4; k++) {
			acc += vec4(float(k + 1), float(ix), float(iy), 0.5); // non-entry Store (cached)
			if (k == 2 && ix > 4) {
				acc.zw = vec2(0.0); // nested narrowed Store_Zero
				acc.xy += vec2(7.0, 9.0);
			}
		}
	}
	o = acc;
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	when JIT_X64 { // x86's code shape
		if jit_ready {
			// Verify non-entry Store / Store_Zero emitted the r13d == 0xFF fast-path check (41 81 FD FF 00 00 00).
			sig := [7]u8{0x41, 0x81, 0xFD, 0xFF, 0x00, 0x00, 0x00}
			hits := 0
			mem_code := m.program.jit_mem
			for i := 0; i + len(sig) <= len(mem_code); i += 1 {
				if slice.equal(mem_code[i:i + len(sig)], sig[:]) {
					hits += 1
				}
			}
			testing.expectf(t, hits >= 3, "expected >=3 runtime r13d==0xFF store checks, found %d", hits)
		}
	}
	for mode in ([2]i32{0, 1}) {
		blk := alloc_block(4)
		(^i32)(&blk[0])^ = mode
		oj, oi: [30][4]f32
		run_f32_fixed(m, blk[:], 10, 3, oj[:], nil)
		run_f32_interp_fixed(m, blk[:], 10, 3, oi[:], nil)
		for px in 0 ..< 30 {
			testing.expectf(t, jit_vec4_bits_eq(oj[px], oi[px]), "mode=%d px=%d: jit=%v interp=%v", mode, px, oj[px], oi[px])
		}
	}

	// 2. Regression tests for the r13d == 0xFF fast-path leaving exec_ymask_valid stale:
	//    (a) Exact mat3 repro at 16x4 with u = 2 (I_Div clobbers ymm7 -> Store(n=1) takes
	//        r13d==0xFF fast path -> Store(n=9) mat3 MUST still expand ymm7);
	//    (b) 2-vec4 struct assignment (n = 8) after I_Div + Store(n=1);
	//    (c) Store_Zero(n > 4) after Cross + Store_Zero(n <= 4) on the r13d==0xFF fast path
	//        (tested both in GLSL and via explicit IR Store_Zero(n=1) -> Store_Zero(n=8)).
	{
		src_mat3 := `#version 310 es
precision highp float;
uniform int u;
out vec4 o;
void main() {
	mat3 m = mat3(5.0);
	float x = 0.0;
	int ix = int(gl_FragCoord.x);
	if (ix >= 0) {
		int q = ix / (u + 3);
		x = float(q);
		m = mat3(float(q) + 1.0);
	}
	o = vec4(x, m[0][0], m[1][1], m[2][2]);
}
`
		mm, em, okm := compile(src_mat3, {profile = .Glsl, stage = .Fragment})
		defer destroy(mm)
		testing.expectf(t, okm, "src_mat3 compile failed:\n%s", format_errors(em, context.temp_allocator))
		if okm {
			blk := alloc_block(4)
			(^i32)(&blk[0])^ = 2
			oj, oi: [64][4]f32
			run_f32_fixed(mm, blk[:], 16, 4, oj[:], nil)
			run_f32_interp_fixed(mm, blk[:], 16, 4, oi[:], nil)
			testing.expect_value(t, oj[0], [4]f32{0, 1, 1, 1})
			for px in 0 ..< 64 {
				testing.expectf(t, jit_vec4_bits_eq(oj[px], oi[px]), "mat3 repro px %d: jit=%v interp=%v", px, oj[px], oi[px])
			}
		}

		src_struct := `#version 310 es
precision highp float;
struct Pair {
	vec4 a;
	vec4 b;
};
uniform int u;
out vec4 o;
void main() {
	Pair p = Pair(vec4(5.0), vec4(6.0));
	Pair pz = Pair(vec4(7.0), vec4(8.0));
	float x = 0.0;
	float z = 9.0;
	int ix = int(gl_FragCoord.x);
	if (ix >= 0) {
		int q = ix / (u + 3);
		x = float(q);
		p = Pair(vec4(float(q) + 1.0), vec4(float(q) + 2.0));
	}
	if (ix >= 0) {
		int q2 = ix / (u + 3);
		z = 0.0;
		pz = Pair(vec4(0.0), vec4(float(q2) * 0.0));
	}
	o = vec4(x + z, p.a.x + pz.a.x, p.b.y + pz.b.y, p.b.w + pz.b.w);
}
`
		ms, es, oks := compile(src_struct, {profile = .Glsl, stage = .Fragment})
		defer destroy(ms)
		testing.expectf(t, oks, "src_struct compile failed:\n%s", format_errors(es, context.temp_allocator))
		if oks {
			blk := alloc_block(4)
			(^i32)(&blk[0])^ = 2
			oj, oi: [64][4]f32
			run_f32_fixed(ms, blk[:], 16, 4, oj[:], nil)
			run_f32_interp_fixed(ms, blk[:], 16, 4, oi[:], nil)
			for px in 0 ..< 64 {
				testing.expectf(t, jit_vec4_bits_eq(oj[px], oi[px]), "struct repro px %d: jit=%v interp=%v", px, oj[px], oi[px])
			}
		}

		// Explicit IR Store_Zero(n=1) -> Store_Zero(n=8) after Cross zeroes ymm7:
		consts_sz := [3][2]u32 {
			{0, 1},
			{1, transmute(u32)f32(0.0)},
			{2, transmute(u32)f32(7.0)},
		}
		outputs_sz := [2]Program_Var {
			{kind = .Stage_Out, location = 0, slot = 8, n = 4, base = .Float},
			{kind = .Stage_Out, location = 1, slot = 12, n = 4, base = .Float},
		}
		code_sz := [?]Instr {
			{op = .Splat, n = 1, dst = 4, a = 2},                      // slot 4 = 7.0
			{op = .Splat, n = 8, dst = 8, a = 2},                      // slots 8..15 = 7.0
			{op = .Splat, n = 3, dst = 16, a = 1},                     // slots 16..18 = 0.0
			{op = .Mask_Cond, dst = MASK_EXEC, a = MASK_EXEC, b = 0},  // ends entry_exec_end; r13d = 0xFF
			{op = .Cross, n = 3, dst = 19, a = 16, b = 16},            // zeroes ymm7; exec_ymask_valid = false
			{op = .Store_Zero, n = 1, dst = 4},                        // fast path (r13d == 0xFF) MUST NOT leave exec_ymask_valid = true!
			{op = .Store_Zero, n = 8, dst = 8},                        // n > 4 MUST expand ymm7 and zero 8..15!
			{op = .F_Add, n = 1, dst = 8, a = 8, b = 4},
		}
		p_sz := Program {
			stage     = .Fragment,
			num_slots = 24,
			num_masks = 2,
			consts    = consts_sz[:],
			outputs   = outputs_sz[:],
			code      = code_sz[:],
		}
		jit_compile(&p_sz)
		defer jit_destroy(&p_sz)
		p_sz_int := p_sz
		p_sz_int.jit_body, p_sz_int.jit_init = nil, nil
		zj0, zj1, zi0, zi1: [16][4]f32
		for &px in zj0 {px = {-1, -1, -1, -1}}
		for &px in zj1 {px = {-1, -1, -1, -1}}
		tjz := [2][][4]f32{zj0[:], zj1[:]}
		tiz := [2][][4]f32{zi0[:], zi1[:]}
		run_targets(&p_sz, nil, 16, 1, tjz[:], temp_scratch())
		run_targets(&p_sz_int, nil, 16, 1, tiz[:], temp_scratch())
		for px in 0 ..< 16 {
			testing.expect_value(t, zj0[px], [4]f32{0, 0, 0, 0})
			testing.expect_value(t, zj1[px], [4]f32{0, 0, 0, 0})
			testing.expect(t, jit_vec4_bits_eq(zj0[px], zi0[px]))
			testing.expect(t, jit_vec4_bits_eq(zj1[px], zi1[px]))
		}
	}
}

@(test)
test_jit_liveness_cross_bb :: proc(t: ^testing.T) {
	// 1. Fails if reverted: packed-slot reuse across two basic blocks (slots 4..11 dead at BB 0 exit,
	//    reused in BB 1). Coarse per-slot cross_bb marks 4..11 cross-BB and emits 16 extra [rbx] stores
	//    (+96..128 B), whereas CFG liveness keeps both blocks register-only.
	{
		inputs := [1]Program_Var{{kind = .Stage_In, location = 0, slot = 0, n = 4, base = .Float}}
		outputs := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 20, n = 4, base = .Float}}
		make_reuse_prog :: proc(tb1: i32, inp: []Program_Var, outp: []Program_Var) -> (Program, [dynamic]Instr) {
			c: [dynamic]Instr
			append(&c, Instr{op = .F_Add, n = 4, dst = 4, a = 0, b = 0})
			append(&c, Instr{op = .F_Mul, n = 4, dst = 8, a = 4, b = 0})
			append(&c, Instr{op = .F_Sub, n = 4, dst = 20, a = 8, b = 4})
			append(&c, Instr{op = .Jump, a = 4})
			append(&c, Instr{op = .F_Mul, n = 4, dst = tb1, a = 0, b = 0})
			append(&c, Instr{op = .F_Add, n = 4, dst = tb1 + 4, a = tb1, b = 0})
			append(&c, Instr{op = .F_Add, n = 4, dst = 20, a = 20, b = tb1 + 4})
			return Program {
				stage     = .Fragment,
				num_slots = 24,
				num_masks = 2,
				inputs    = inp,
				outputs   = outp,
				code      = c[:],
			}, c
		}
		p_reused, c1 := make_reuse_prog(4, inputs[:], outputs[:])
		defer {
			delete(c1)
			jit_destroy(&p_reused)
		}
		p_distinct, c2 := make_reuse_prog(12, inputs[:], outputs[:])
		defer {
			delete(c2)
			jit_destroy(&p_distinct)
		}
		jit_compile(&p_reused)
		jit_compile(&p_distinct)
		when JIT_ENABLED {
			if jit_ready {
				testing.expectf(
					t,
					len(p_reused.jit_mem) <= len(p_distinct.jit_mem) + 16,
					"expected packed-slot reuse across BBs to omit dead [rbx] stores: reused=%d B vs distinct=%d B",
					len(p_reused.jit_mem),
					len(p_distinct.jit_mem),
				)
			}
		}
	}

	// 2. Adversarial proof-negative cases where values ARE live across BB boundaries:
	//    - value live across an if/else diamond join;
	//    - loop-carried value live across a loop back-edge;
	//    - dynamic array (dyn_slots) next to BB-local temporaries;
	//    - whole >16-component writes (`float[20]` and 20-slot `Big` struct -> Store with n=20,
	//      exercising `idx >= 16` in `need_mem_write`) live out of an `if` block and read after it;
	//    - partial-lane discard after writing stage output.
	{
		src := `#version 310 es
precision highp float;
struct Big {
	mat4 m;
	vec4 tail;
};
out vec4 o;
void main() {
	int ix = int(floor(gl_FragCoord.x));
	int iy = int(floor(gl_FragCoord.y));
	vec4 pre_diamond = vec4(float(ix) * 0.5, float(iy) * 0.25, 1.5, 2.5);
	float arr[3];
	arr[0] = pre_diamond.x + 1.0;
	arr[1] = pre_diamond.y + 2.0;
	arr[2] = 3.5;

	float fa20[20] = float[20](
		1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
		11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0
	);
	Big bg = Big(mat4(1.0), vec4(4.0, 5.0, 6.0, 7.0));
	if (((ix + iy) & 1) == 0) {
		fa20 = float[20](
			101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0,
			111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0, 120.0
		);
		bg = Big(mat4(2.0), vec4(9.0, 8.0, 7.0, 6.0));
	}
	vec4 hi20 = vec4(fa20[16], fa20[17], fa20[18], fa20[19]) * 0.01;

	// Loop-carried state across back-edge + dynamic array indexing inside loop.
	vec4 carry = (bg.m[0] + bg.m[1] + bg.m[2] + bg.m[3]) * 0.1 + bg.tail + hi20;
	for (int k = 0; k < 4; k++) {
		vec4 tmp = vec4(float(k), arr[clamp((ix + k) % 3, 0, 2)], carry.z * 0.5, 1.0);
		if (k == 2 && ix == 1 && iy == 1) {
			o = vec4(-1.0);
			discard;
		}
		carry = carry * 0.75 + tmp;
	}
	o = carry + pre_diamond;
}
`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
		if !ok {
			return
		}
		has_wide_store := false
		for ins in m.program.code {
			if ins.op == .Store && ins.n >= 20 {
				has_wide_store = true
				break
			}
		}
		testing.expect(t, has_wide_store, "expected whole-aggregate Store with n >= 20")

		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil
		oj, oi: [36][4]f32
		for &px in oj {px = {-99, -99, -99, -99}}
		for &px in oi {px = {-99, -99, -99, -99}}
		run_f32(&m.program, nil, 6, 6, oj[:], temp_scratch())
		run_f32(&p_int, nil, 6, 6, oi[:], temp_scratch())
		for px in 0 ..< 36 {
			testing.expectf(t, jit_vec4_bits_eq(oj[px], oi[px]), "px %d: jit=%v interp=%v", px, oj[px], oi[px])
		}
	}
}

@(test)
test_jit_texture_same_bb :: proc(t: ^testing.T) {
	// 1. Relative two-program comparison: 6 dirty accumulators (10..15) + coords (8..9)
	//    stay in ymm8..15 across 6 Texel_Fetch ops in one BB vs the identical sequence with
	//    BB-splitting fallthrough Jumps after each Texel_Fetch (which spill & reload [rbx]).
	{
		consts := [1][2]u32{{6, 0}}
		outputs := [1]Program_Var{{slot = 20, n = 4}}
		code_same := make([dynamic]Instr, 0, 56, context.temp_allocator)
		code_split := make([dynamic]Instr, 0, 64, context.temp_allocator)
		for k in i32(0) ..< 8 {
			append(&code_same, Instr{op = .I_Add, n = 1, dst = 8 + k, a = k, b = 6})
			append(&code_split, Instr{op = .I_Add, n = 1, dst = 8 + k, a = k, b = 6})
		}
		for _ in i32(0) ..< 6 {
			append(&code_same, Instr{op = .Texel_Fetch, n = 2, k = 0, dst = 16, a = 8, b = 6})
			append(&code_same, Instr{op = .F_Add, n = 4, dst = 12, a = 12, b = 16})
			append(&code_same, Instr{op = .F_Add, n = 2, dst = 10, a = 10, b = 12})

			append(&code_split, Instr{op = .Jump, a = i32(len(code_split) + 1)})
			append(&code_split, Instr{op = .Texel_Fetch, n = 2, k = 0, dst = 16, a = 8, b = 6})
			append(&code_split, Instr{op = .Jump, a = i32(len(code_split) + 1)})
			append(&code_split, Instr{op = .F_Add, n = 4, dst = 12, a = 12, b = 16})
			append(&code_split, Instr{op = .F_Add, n = 2, dst = 10, a = 10, b = 12})
		}
		append(&code_same, Instr{op = .F_Add, n = 2, dst = 12, a = 12, b = 10})
		append(&code_same, Instr{op = .Mov, n = 4, dst = 20, a = 12})
		append(&code_split, Instr{op = .F_Add, n = 2, dst = 12, a = 12, b = 10})
		append(&code_split, Instr{op = .Mov, n = 4, dst = 20, a = 12})

		p_same := Program {
			code      = code_same[:],
			consts    = consts[:],
			outputs   = outputs[:],
			num_slots = 24,
			num_masks = 2,
			stage     = .Fragment,
		}
		jit_compile(&p_same)
		defer jit_destroy(&p_same)

		p_split := Program {
			code      = code_split[:],
			consts    = consts[:],
			outputs   = outputs[:],
			num_slots = 24,
			num_masks = 2,
			stage     = .Fragment,
		}
		jit_compile(&p_split)
		defer jit_destroy(&p_split)

		when JIT_X64 { // x86's code shape
			if jit_ready {
				testing.expectf(
					t,
					// Both programs carry the same bound-channel subroutines.
					len(p_same.jit_mem) + 150 < len(p_split.jit_mem),
					"expected single-BB texture caching to shrink emission: same_bb=%d B vs split_bb=%d B",
					len(p_same.jit_mem),
					len(p_split.jit_mem),
				)
			}
		}
	}

	// 2. Adversarial mixed bound + unbound callback execution in one basic block:
	//    - all 8 ymm8..15 occupied by BB-local dirty values across texture(), textureLod()
	//      on sampler2DArray, and texelFetch();
	//    - computed dirty coords, bias, lod, and array layer read by unbound callbacks;
	//    - sampler callback actively clobbers YMM registers via #simd[8]f32 arithmetic.
	{
		src := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform highp sampler2DArray s2;
out vec4 o;
void main() {
	float x = gl_FragCoord.x;
	float y = gl_FragCoord.y;
	float k0 = x * 0.25 + 1.0;
	float k1 = y * 0.50 + 2.0;
	float k2 = (x + y) * 0.125 + 3.0;
	float k3 = (x - y) * 0.375 + 4.0;
	float k4 = x * y * 0.0625 + 5.0;
	float k5 = x * 0.75 - y * 0.25 + 6.0;
	float k6 = y * 0.75 - x * 0.125 + 7.0;
	float k7 = (x * 2.0 + y) * 0.1 + 8.0;

	vec2 uv = vec2(fract(k0 * 0.31), fract(k1 * 0.47));
	float bias = k2 * 0.1;
	vec4 t0 = texture(s0, uv, bias);

	float layer = floor(mod(x + y, 3.0));
	float lod = k3 * 0.25;
	vec4 t2 = textureLod(s2, vec3(uv.yx, layer), lod);

	ivec2 ip = ivec2(int(x) & 3, int(y) & 3);
	int ilod = int(x) & 1;
	vec4 t1 = texelFetch(s1, ip, ilod);

	float keep = k0 + k1 * 1.1 + k2 * 1.2 + k3 * 1.3 + k4 * 1.4 + k5 * 1.5 + k6 * 1.6 + k7 * 1.7;
	o = t0 * 0.5 + t1 * 0.75 + t2 * 0.25 + vec4(keep, k4 - k5, k6 - k7, 1.0);
}
`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "adv compile failed:\n%s", format_errors(errs, context.temp_allocator))
		if !ok {
			return
		}

		img0_data: [16 * 4]f32
		img1_data: [16 * 4]f32
		for i in 0 ..< 16 {
			img0_data[i * 4 + 0] = f32(i) * 0.25
			img0_data[i * 4 + 1] = f32(16 - i) * 0.125
			img0_data[i * 4 + 2] = f32(i % 5) * 0.5
			img0_data[i * 4 + 3] = 1.0
			img1_data[i * 4 + 0] = f32(i) * 1.5 + 3.0
			img1_data[i * 4 + 1] = f32(i) * 0.5 + 1.0
			img1_data[i * 4 + 2] = f32(i & 3) * 2.0
			img1_data[i * 4 + 3] = 0.75
		}
		imgs_both := [2]Channel_Image {
			{data = img0_data[:], width = 4, height = 4, components = 4, filter = .Linear},
			{data = img1_data[:], width = 4, height = 4, components = 4, filter = .Nearest},
		}
		imgs_only0 := [2]Channel_Image {
			{data = img0_data[:], width = 4, height = 4, components = 4, filter = .Nearest},
			{},
		}
		imgs_only1 := [2]Channel_Image {
			{},
			{data = img1_data[:], width = 4, height = 4, components = 4, filter = .Nearest},
		}

		for texs, case_idx in ([4][]Channel_Image{nil, imgs_both[:], imgs_only0[:], imgs_only1[:]}) {
			oj, oi: [32][4]f32
			run_f32_fixed(m, nil, 8, 4, oj[:], texs)
			run_f32_interp_fixed(m, nil, 8, 4, oi[:], texs)
			for px in 0 ..< 32 {
				for c in 0 ..< 4 {
					diff := abs(oj[px][c] - oi[px][c])
					testing.expectf(
						t,
						diff <= 1e-5,
						"case %d px %d comp %d: jit=%v interp=%v",
						case_idx, px, c, oj[px], oi[px],
					)
				}
			}
		}
	}
}

@(test)
test_jit_texture_dead_components :: proc(t: ^testing.T) {
	// 1. Fails if reverted: reading only .r from 2 texelFetch + 2 texture ops must emit
	//    substantially smaller bound-channel stubs than reading all .rgba (> 250 B smaller).
	{
		src_r := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform sampler2D s2;
out vec4 o;
void main() {
	ivec2 ip = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
	vec2 uv = gl_FragCoord.xy * 0.125;
	float r0 = texelFetch(s0, ip, 0).r;
	float r1 = texelFetch(s0, ip + ivec2(1, 0), 0).r;
	float r2 = texture(s1, uv).r;
	float r3 = texture(s1, uv + vec2(0.25)).r;
	vec4 unused_tap = texture(s2, uv);
	o = vec4(r0 + r1 + r2 + r3, 0.0, 0.0, 1.0);
}
`
		src_rgba := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform sampler2D s2;
out vec4 o;
void main() {
	ivec2 ip = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
	vec2 uv = gl_FragCoord.xy * 0.125;
	vec4 a0 = texelFetch(s0, ip, 0);
	vec4 a1 = texelFetch(s0, ip + ivec2(1, 0), 0);
	vec4 a2 = texture(s1, uv);
	vec4 a3 = texture(s1, uv + vec2(0.25));
	vec4 a4 = texture(s2, uv);
	o = a0 + a1 + a2 + a3 + a4;
}
`
		mr, er, ok_r := compile(src_r, {profile = .Glsl, stage = .Fragment})
		defer destroy(mr)
		m4, e4, ok_4 := compile(src_rgba, {profile = .Glsl, stage = .Fragment})
		defer destroy(m4)
		testing.expectf(t, ok_r, "src_r compile failed:\n%s", format_errors(er, context.temp_allocator))
		testing.expectf(t, ok_4, "src_rgba compile failed:\n%s", format_errors(e4, context.temp_allocator))
		if !ok_r || !ok_4 {
			return
		}
		when JIT_X64 { // x86's code shape
			if jit_ready {
				testing.expectf(
					t,
					len(mr.program.jit_mem) + 250 < len(m4.program.jit_mem),
					"expected dead-component trimming to save >250 B: .r=%d B vs .rgba=%d B",
					len(mr.program.jit_mem),
					len(m4.program.jit_mem),
				)
			}
		}
	}

	// 2. Adversarial component masks (.r, .g, .rg, .b, .a, .rgb, .rgba, unused 0x0)
	//    across 1-, 2-, and 4-component Nearest and Linear bound images + unbound
	//    counting callback (including OOB texelFetch lanes).
	{
		src := `#version 310 es
precision highp float;
uniform sampler2D s0;
uniform sampler2D s1;
uniform sampler2D s2;
uniform sampler2D s3;
uniform sampler2D s4;
uniform sampler2D s5;
uniform sampler2D s6;
uniform sampler2D s7;
out vec4 o;
void main() {
	int ix = int(gl_FragCoord.x) - 1; // lane 0 is -1 (OOB for texelFetch)
	int iy = int(gl_FragCoord.y);
	ivec2 ip = ivec2(ix, iy);
	vec2 uv = (gl_FragCoord.xy + vec2(0.37, 0.61)) * 0.25;

	float c_r  = texelFetch(s0, ip, 0).r;
	float c_g  = texelFetch(s1, ip, 0).g;
	vec2  c_rg = texture(s2, uv).rg;
	float c_b  = texture(s3, uv).b;
	float c_a  = texture(s4, uv).a;
	vec3  c_3  = texelFetch(s5, ip, 0).rgb;
	vec4  c_4  = texture(s6, uv);
	vec4  dead0 = texture(s7, uv);
	vec4  dead1 = texelFetch(s7, ip, 0);

	o = vec4(
		c_r + c_rg.x + c_3.x + c_4.x,
		c_g + c_rg.y + c_3.y + c_4.y,
		c_b + c_3.z + c_4.z,
		c_a + c_4.w
	);
}
`
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator))
		if !ok {
			return
		}

		tex1: [16 * 1]f32
		tex2: [16 * 2]f32
		tex4: [16 * 4]f32
		for i in 0 ..< 16 {
			tex1[i] = f32(i + 1) * 0.25
			tex2[i * 2 + 0] = f32(i + 1) * 0.5
			tex2[i * 2 + 1] = f32(16 - i) * 0.125
			tex4[i * 4 + 0] = f32(i) * 0.2 + 0.1
			tex4[i * 4 + 1] = f32(i % 5) * 0.3 + 0.2
			tex4[i * 4 + 2] = f32(i & 3) * 0.4 + 0.3
			tex4[i * 4 + 3] = f32(i % 3) * 0.25 + 0.25
		}

		for comps in ([3]int{1, 2, 4}) {
			data := tex1[:] if comps == 1 else (tex2[:] if comps == 2 else tex4[:])
			for filt in ([2]Channel_Filter{.Nearest, .Linear}) {
				for mode in 0 ..< 3 {
					imgs: [8]Channel_Image
					for ch in 0 ..< 8 {
						bind := mode == 0 || (mode == 1 && (ch & 1) == 0) || (mode == 2 && ch != 7)
						if bind {
							imgs[ch] = {data = data, width = 4, height = 4, components = comps, filter = filt}
						}
					}
					oj, oi: [24][4]f32
					run_f32_fixed(m, nil, 6, 4, oj[:], imgs[:])
					run_f32_interp_fixed(m, nil, 6, 4, oi[:], imgs[:])
					for px in 0 ..< 24 {
						for c in 0 ..< 4 {
							diff := abs(oj[px][c] - oi[px][c])
							testing.expectf(
								t,
								diff <= 1e-5,
								"comps=%d filt=%v mode=%d px=%d c=%d: jit=%v interp=%v",
								comps, filt, mode, px, c, oj[px], oi[px],
							)
						}
					}
				}
			}
		}
	}
}

@(test)
test_jit_load_buf_bounds_and_cold :: proc(t: ^testing.T) {
	// 1. Relative two-program comparison: 8 vec4 buffer loads (Load_Buf n=4, stride=1,
	//    loading 32 words) share one uniform bounds check and one cold OOB/big-buf stub per
	//    op, emitting smaller code than 20 scalar Load_Buf(n=1, stride=1) loads (20 words).
	{
		fills_sz := [1]Uniform_Fill{{slot = 0, offset = 0, base = .Uint}}
		outputs_sz := [1]Program_Var{{kind = .Stage_Out, location = 0, slot = 4, n = 4, base = .Float}}
		code_v4 := make([dynamic]Instr, 0, 20, context.temp_allocator)
		code_f1 := make([dynamic]Instr, 0, 44, context.temp_allocator)
		for i in i32(0) ..< 8 {
			dst4 := i32(4) if i == 0 else i32(8)
			append(&code_v4, Instr{op = .Load_Buf, n = 4, k = 0, dst = dst4, a = 0, b = 1, c = i * 4})
			if i > 0 {
				append(&code_v4, Instr{op = .F_Add, n = 4, dst = 4, a = 4, b = 8})
			}
		}
		for i in i32(0) ..< 20 {
			dst1 := i32(4) if i == 0 else i32(8)
			append(&code_f1, Instr{op = .Load_Buf, n = 1, k = 0, dst = dst1, a = 0, b = 1, c = i})
			if i > 0 {
				append(&code_f1, Instr{op = .F_Add, n = 1, dst = 4, a = 4, b = 8})
			}
		}
		append(&code_f1, Instr{op = .Splat, n = 4, dst = 4, a = 4})

		ptr_offsets_sz := [1]int{8}
		p_v4 := Program {
			code        = code_v4[:],
			fills       = fills_sz[:],
			outputs     = outputs_sz[:],
			num_slots   = 16,
			num_masks   = 2,
			ptr_offsets = ptr_offsets_sz[:],
			stage       = .Fragment,
		}
		jit_compile(&p_v4)
		defer jit_destroy(&p_v4)

		p_f1 := Program {
			code        = code_f1[:],
			fills       = fills_sz[:],
			outputs     = outputs_sz[:],
			num_slots   = 16,
			num_masks   = 2,
			ptr_offsets = ptr_offsets_sz[:],
			stage       = .Fragment,
		}
		jit_compile(&p_f1)
		defer jit_destroy(&p_f1)

		when JIT_ENABLED {
			if jit_ready {
				testing.expectf(
					t,
					len(p_v4.jit_mem) < len(p_f1.jit_mem),
					"expected shared bounds check & cold stubs on Load_Buf(n=4): 8x_v4=%d B vs 20x_f1=%d B",
					len(p_v4.jit_mem),
					len(p_f1.jit_mem),
				)
			}
		}
	}

	// 2. Adversarial uniform & divergent bounds (in-bounds, straddling buf_len, index == len,
	//    all-OOB, and u32(max) 32-bit wraparound) for n = 1, 2, 4 (and 3), passing every buffer
	//    as a sub-slice of a larger backing array whose words past the end hold non-zero sentinels
	//    (catches off-by-one `lea [rax + (n - 2)]` and `ja` vs `jae` overreads!).
	src := `#version 310 es
precision highp float;
push P {
    uint uMode;
    uint uIdx;
    readonly float* f;
    readonly vec2*  v2;
    readonly vec4*  v4;
} p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
	uint lane = uint(int(gl_FragCoord.y) * 4 + int(gl_FragCoord.x));
	uint w = p.uIdx;
	if (p.uMode == 1u) {
		if      (lane == 0u) w = 0u;
		else if (lane == 1u) w = p.uIdx;
		else if (lane == 2u) w = p.uIdx + 1u;
		else if (lane == 3u) w = p.uIdx + 2u;
		else if (lane == 4u) w = p.uIdx + 3u;
		else if (lane == 5u) w = 0x7fffffffu;
		else if (lane == 6u) w = 0xfffffffeu;
		else                 w = 0xffffffffu;
	}
	o0 = p.v4[w];
	o1 = vec4(p.v2[w], p.f[w], p.f[w + 3u]);
}
`
	// Direct stride=1, off=0 IR program emitting separate outputs for n = 4 (t0.xyzw),
	// n = 2 (t1.xy), n = 1 (t1.z), and n = 3 (t1.w = comp 2), driven in both uniform
	// (uMode == 0 -> all 8 lanes use uIdx) and divergent (uMode == 1 -> uIdx + lane_x) modes.
	fills := [2]Uniform_Fill {
		{slot = 0, offset = 0, base = .Uint}, // uIdx
		{slot = 1, offset = 4, base = .Uint}, // uMode (0 = uniform, 1 = divergent)
	}
	inputs := [1]Program_Var{{kind = .Frag_Coord, slot = 2, n = 2, base = .Float}}
	outputs := [2]Program_Var {
		{kind = .Stage_Out, location = 0, slot = 16, n = 4, base = .Float},
		{kind = .Stage_Out, location = 1, slot = 20, n = 4, base = .Float},
	}
	consts := [1][2]u32{{4, 0}}
	code_ir := [?]Instr {
		{op = .F_To_U, n = 1, dst = 5, a = 2},                        // lane_x 0..7
		{op = .I_Mul, n = 1, dst = 5, a = 5, b = 1},                  // 0 when uMode==0, lane_x when uMode==1
		{op = .I_Add, n = 1, dst = 6, a = 0, b = 5},                  // idx = uIdx (+ lane_x)
		{op = .Load_Buf, n = 4, k = 0, dst = 16, a = 6, b = 1, c = 0}, // n = 4 -> t0.xyzw
		{op = .Load_Buf, n = 2, k = 0, dst = 20, a = 6, b = 1, c = 0}, // n = 2 -> t1.xy
		{op = .Load_Buf, n = 1, k = 0, dst = 22, a = 6, b = 1, c = 0}, // n = 1 -> t1.z
		{op = .Load_Buf, n = 3, k = 0, dst = 8,  a = 6, b = 1, c = 0}, // n = 3 -> t1.w = slot 10
		{op = .Mov, n = 1, dst = 23, a = 10},
	}
	ptr_offs := [1]int{8}
	p_ir := Program {
		code        = code_ir[:],
		fills       = fills[:],
		inputs      = inputs[:],
		outputs     = outputs[:],
		consts      = consts[:],
		num_slots   = 28,
		num_masks   = 2,
		ptr_offsets = ptr_offs[:],
		stage       = .Fragment,
	}
	jit_compile(&p_ir)
	defer jit_destroy(&p_ir)
	p_ir_int := p_ir
	p_ir_int.jit_body, p_ir_int.jit_init = nil, nil

	m2, errs2, ok2 := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m2)
	testing.expectf(t, ok2, "src compile failed:\n%s", format_errors(errs2, context.temp_allocator))
	if !ok2 {
		return
	}
	p_m2_int := m2.program
	p_m2_int.jit_body, p_m2_int.jit_init = nil, nil

	// Backing array with 32 words: sub-slices [:10] and [:12] leave non-zero float sentinels
	// immediately past `len(buf)` so any 1-word overread returns 930.0+ instead of 0.0!
	backing_words: [32]u32
	for i in 0 ..< 12 {
		backing_words[i] = transmute(u32)(f32(i + 1) * 1.25)
	}
	for i in 12 ..< len(backing_words) {
		backing_words[i] = transmute(u32)f32(800 + i * 13)
	}
	// Overwrite indices 10..11 with sentinels when testing len == 10, then restore for len == 12.
	test_indices := [?]u32 {
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 100,
		0x7FFF_FFFE, 0x8000_0000, 0xFFFF_FFFC, 0xFFFF_FFFD, 0xFFFF_FFFE, 0xFFFF_FFFF,
	}
	for sub_len in ([2]int{10, 12}) {
		for i in 0 ..< len(backing_words) {
			if i < sub_len {
				backing_words[i] = transmute(u32)(f32(i + 1) * 1.25)
			} else {
				backing_words[i] = transmute(u32)f32(900 + i * 17)
			}
		}
		sub := backing_words[:sub_len]
		sub_ptr, sub_sp := span_of(sub)
		for mode in u32(0) ..= 1 {
			for u_idx in test_indices {
				unif_ir: [16]u8
				(^u32)(&unif_ir[0])^ = u_idx
				(^u32)(&unif_ir[4])^ = mode
				(^u64)(&unif_ir[8])^ = sub_ptr
				tj0, tj1, ti0, ti1: [16][4]f32
				tjs := [2][][4]f32{tj0[:], tj1[:]}
				tis := [2][][4]f32{ti0[:], ti1[:]}
				run_targets(&p_ir, unif_ir[:], 8, 2, tjs[:], temp_scratch(), {spans = {sub_sp}})
				run_targets(&p_ir_int, unif_ir[:], 8, 2, tis[:], temp_scratch(), {spans = {sub_sp}})
				for px in 0 ..< 16 {
					testing.expectf(
						t,
						jit_vec4_bits_eq(tj0[px], ti0[px]),
						"IR len=%d mode=%d uIdx=0x%x t0 px=%d: jit=%v interp=%v",
						sub_len, mode, u_idx, px, tj0[px], ti0[px],
					)
					testing.expectf(
						t,
						jit_vec4_bits_eq(tj1[px], ti1[px]),
						"IR len=%d mode=%d uIdx=0x%x t1 px=%d: jit=%v interp=%v",
						sub_len, mode, u_idx, px, tj1[px], ti1[px],
					)
				}

				Lb_Push :: struct { uMode, uIdx: u32, f, v2, v4: u64 }
				lbpush := Lb_Push{uMode = mode, uIdx = u_idx, f = sub_ptr, v2 = sub_ptr, v4 = sub_ptr}
				gj0, gj1, gi0, gi1: [8][4]f32
				gjs := [2][][4]f32{gj0[:], gj1[:]}
				gis := [2][][4]f32{gi0[:], gi1[:]}
				run_targets(&m2.program, mem.ptr_to_bytes(&lbpush), 4, 2, gjs[:], temp_scratch(), {spans = {sub_sp}})
				run_targets(&p_m2_int, mem.ptr_to_bytes(&lbpush), 4, 2, gis[:], temp_scratch(), {spans = {sub_sp}})
				for px in 0 ..< 8 {
					testing.expectf(
						t,
						jit_vec4_bits_eq(gj0[px], gi0[px]),
						"GLSL len=%d mode=%d uIdx=0x%x t0 px=%d: jit=%v interp=%v",
						sub_len, mode, u_idx, px, gj0[px], gi0[px],
					)
					testing.expectf(
						t,
						jit_vec4_bits_eq(gj1[px], gi1[px]),
						"GLSL len=%d mode=%d uIdx=0x%x t1 px=%d: jit=%v interp=%v",
						sub_len, mode, u_idx, px, gj1[px], gi1[px],
					)
				}
			}
		}
	}

	// Sparse > 2^31-word (> 8 GiB) buffer: commit page 0 and the page at 2^31 words,
	// with non-zero sentinels placed immediately past BIG_WORDS on the committed high page.
	BIG_WORDS :: (int(1) << 31) + 6
	BIG_BYTES :: uint(BIG_WORDS + 16) * size_of(u32)
	if reserved, rerr := virtual.reserve(BIG_BYTES); rerr == .None && len(reserved) >= int(BIG_BYTES) {
		defer virtual.release(raw_data(reserved), len(reserved))
		hi_byte_off := uint(1) << 33 // (1 << 31) * 4 bytes (page-aligned)
		c0 := virtual.commit(raw_data(reserved), 4096)
		c1 := virtual.commit(([^]byte)(raw_data(reserved))[hi_byte_off:], 4096)
		if c0 == .None && c1 == .None {
			big_backing := mem.slice_ptr((^u32)(raw_data(reserved)), BIG_WORDS + 10)
			for i in 0 ..< 8 {
				big_backing[i] = transmute(u32)(f32(i + 1) * 2.5)
			}
			for i in 0 ..< 6 {
				big_backing[(int(1) << 31) + i] = transmute(u32)(f32(i + 10) * 0.5)
			}
			for i in 6 ..< 16 {
				big_backing[(int(1) << 31) + i] = transmute(u32)f32(700 + i * 19)
			}
			big_ptr := u64(uintptr(raw_data(reserved)))
			big_sp := Gpu_Span{base = big_ptr, bytes = reserved[:BIG_WORDS * 4]}
			big_indices := [?]u32 {
				0,
				2,
				0x8000_0000,
				0x8000_0002, // all 4 in bounds above 2^31
				0x8000_0003, // 3 in bounds + 1 OOB above 2^31 (straddling sentinel!)
				0x8000_0004, // 2 in bounds + 2 OOB above 2^31
				0x8000_0005, // 1 in bounds + 3 OOB above 2^31 (n=2 straddling sentinel!)
				0x8000_0006, // index == len above 2^31 (n=1 sentinel!)
				0xFFFF_FFFE, // wraps 0xFFFF_FFFE, 0xFFFF_FFFF (OOB), 0, 1 (in bounds at page 0!)
			}
			for mode in u32(0) ..= 1 {
				for u_idx in big_indices {
					unif_ir: [16]u8
					(^u32)(&unif_ir[0])^ = u_idx
					(^u32)(&unif_ir[4])^ = mode
					(^u64)(&unif_ir[8])^ = big_ptr
					tj0, tj1, ti0, ti1: [16][4]f32
					tjs := [2][][4]f32{tj0[:], tj1[:]}
					tis := [2][][4]f32{ti0[:], ti1[:]}
					run_targets(&p_ir, unif_ir[:], 8, 2, tjs[:], temp_scratch(), {spans = {big_sp}})
					run_targets(&p_ir_int, unif_ir[:], 8, 2, tis[:], temp_scratch(), {spans = {big_sp}})
					for px in 0 ..< 16 {
						testing.expectf(t, jit_vec4_bits_eq(tj0[px], ti0[px]), "IR >2^31 mode=%d uIdx=0x%x t0 px=%d: jit=%v interp=%v", mode, u_idx, px, tj0[px], ti0[px])
						testing.expectf(t, jit_vec4_bits_eq(tj1[px], ti1[px]), "IR >2^31 mode=%d uIdx=0x%x t1 px=%d: jit=%v interp=%v", mode, u_idx, px, tj1[px], ti1[px])
					}
				}
			}
		}
	}
}

// ---- compute in the JIT ---------------------------------------------------------------

// Whether the compute JIT is expected to compile `p` on this machine.
@(private = "file")
cjit_available :: proc() -> bool {
	when JIT_ENABLED {
		return jit_ready
	} else {
		return false
	}
}

@(private = "file")
cjit_rand :: proc(state: ^u32) -> u32 {
	x := state^
	x ~= x << 13
	x ~= x >> 17
	x ~= x << 5
	state^ = x
	return x
}

// A buffer or image of a compute run, with `CJIT_PAD` sentinel words or bytes
// past what run_compute is given.
CJIT_PAD :: 16

@(private = "file")
Cjit_Image :: struct {
	w, h, stride: int, // stride 0: tight
	format:       Image_Format,
}

@(private = "file")
Cjit_Run :: struct {
	mod:      ^Module,
	bufs:     [][]u32, // backing arrays, CJIT_PAD words longer than given
	given:    [][]u32,
	imgs:     [][]u8,
	push:     []u8,
	spans:    []Gpu_Span,
	textures: []Channel_Image,
	opts:     Run_Options,
}

@(private = "file")
cjit_pack_push :: proc(m: ^Module, r: ^Cjit_Run) {
	bi, imi, ti, si := 0, 0, 0, 0
	for f in m.push.fields {
		#partial switch f.kind {
		case .Pointer:
			if bi < len(r.given) {
				ptr := u64(uintptr(raw_data(r.given[bi])))
				mem.copy(&r.push[f.offset], &ptr, 8)
				r.spans[bi] = {base = ptr, bytes = slice.to_bytes(r.given[bi])}
			} else {
				zero := u64(0)
				mem.copy(&r.push[f.offset], &zero, 8)
			}
			bi += 1
		case .Image:
			idx := u32(imi)
			mem.copy(&r.push[f.offset], &idx, 4)
			imi += 1
		case .Texture:
			idx := u32(ti)
			mem.copy(&r.push[f.offset], &idx, 4)
			ti += 1
		case .Sampler:
			h := oplat_sampler_index(r.textures[si].filter, r.textures[si].wrap) if si < len(r.textures) else u32(0)
			mem.copy(&r.push[f.offset], &h, 4)
			si += 1
		}
	}
}

@(private = "file")
cjit_make_run :: proc(m: ^Module, block: []u8, buf_words: []int, imgs: []Cjit_Image, seed: u32, init: proc(bi: int, words: []u32) = nil, textures: []Channel_Image = nil) -> Cjit_Run {
	r: Cjit_Run
	r.mod = m
	st := seed | 1
	r.bufs = make([][]u32, len(buf_words), context.temp_allocator)
	r.given = make([][]u32, len(buf_words), context.temp_allocator)
	for n, i in buf_words {
		r.bufs[i] = make([]u32, n + CJIT_PAD, context.temp_allocator)
		for &w in r.bufs[i] {
			w = cjit_rand(&st)
		}
		if init != nil {
			init(i, r.bufs[i][:n])
		}
		r.given[i] = r.bufs[i][:n]
	}
	r.imgs = make([][]u8, len(imgs), context.temp_allocator)
	sims := make([]Storage_Image, len(imgs), context.temp_allocator)
	for im, i in imgs {
		tb := image_texel_bytes(im.format)
		stride := im.stride if im.stride != 0 else im.w * tb
		size := (im.h - 1) * stride + im.w * tb if im.w > 0 && im.h > 0 else 0
		r.imgs[i] = make([]u8, size + CJIT_PAD, context.temp_allocator)
		for &b in r.imgs[i] {
			b = u8(cjit_rand(&st))
		}
		sims[i] = {data = r.imgs[i][:size], width = im.w, height = im.h, stride = im.stride, format = im.format}
	}
	r.push = alloc_block(max(m.push.size, 1))
	if len(block) > 0 {
		copy(r.push, block[:min(len(block), len(r.push))])
	}
	r.spans = make([]Gpu_Span, len(buf_words), context.temp_allocator)
	r.textures = textures
	cjit_pack_push(m, &r)
	r.opts = {
		images   = sims,
		spans    = r.spans,
		textures = textures,
		samplers = OPLAT_SAMPLERS[:] if len(textures) > 0 else nil,
	}
	return r
}

@(private = "file")
cjit_clone_run :: proc(r: Cjit_Run) -> Cjit_Run {
	c := r
	c.bufs = make([][]u32, len(r.bufs), context.temp_allocator)
	c.given = make([][]u32, len(r.bufs), context.temp_allocator)
	for b, i in r.bufs {
		c.bufs[i] = slice.clone(b, context.temp_allocator)
		c.given[i] = c.bufs[i][:len(r.given[i])]
	}
	c.imgs = make([][]u8, len(r.imgs), context.temp_allocator)
	sims := slice.clone(r.opts.images, context.temp_allocator)
	for b, i in r.imgs {
		c.imgs[i] = slice.clone(b, context.temp_allocator)
		sims[i].data = c.imgs[i][:len(r.opts.images[i].data)]
	}
	c.push = slice.clone(r.push, context.temp_allocator)
	c.spans = make([]Gpu_Span, len(r.spans), context.temp_allocator)
	cjit_pack_push(r.mod, &c)
	c.opts.images = sims
	c.opts.spans = c.spans
	return c
}

// Every word of every buffer and every byte of every image (sentinels
// included) equal, NaNs too; reports the first difference of each.
@(private = "file")
cjit_expect_same :: proc(t: ^testing.T, what: string, a, b: Cjit_Run, words_same: proc(buf, word: int, a, b: u32) -> bool = nil, loc := #caller_location) -> bool {
	same := true
	for _, i in a.bufs {
		for w, j in a.bufs[i] {
			if w != b.bufs[i][j] && (words_same == nil || !words_same(i, j, w, b.bufs[i][j])) {
				testing.expectf(t, false, "%s: buffer %d word %d (of %d): jit %08x interp %08x", what, i, j, len(a.given[i]), w, b.bufs[i][j], loc = loc)
				same = false
				break
			}
		}
	}
	for _, i in a.imgs {
		f := a.opts.images[i].format
		x, y := a.imgs[i], b.imgs[i]
		for j in 0 ..< len(x) {
			if x[j] != y[j] {
				testing.expectf(t, false, "%s: image %d (%v) byte %d (of %d): jit %v interp %v", what, i, f, j, len(a.opts.images[i].data), x[j], y[j], loc = loc)
				same = false
				break
			}
		}
	}
	return same
}

@(private = "file")
cjit_interp :: proc(p: ^Program, uniforms: []u8, groups: [3]int, opts: Run_Options, first_group := 0, group_count := -1) {
	sb, si := p.jit_body, p.jit_init
	p.jit_body, p.jit_init = nil, nil
	defer p.jit_body, p.jit_init = sb, si
	run_compute(p, uniforms, groups, temp_scratch(), opts, first_group, group_count)
}

// Runs `m` in the JIT and in the interpreter on copies of the same inputs and
// expects identical memory; also that the JIT compiled it (`want_jit`) when
// this machine has one.
@(private = "file")
cjit_compare :: proc(t: ^testing.T, what: string, m: ^Module, block: []u8, groups: [3]int, buf_words: []int, imgs: []Cjit_Image = nil, seed: u32 = 1, want_jit := true, first_group := 0, group_count := -1, init: proc(bi: int, words: []u32) = nil, words_same: proc(buf, word: int, a, b: u32) -> bool = nil, textures: []Channel_Image = nil, loc := #caller_location) -> bool {
	if cjit_available() {
		testing.expectf(t, (m.program.jit_body != nil) == want_jit, "%s: jit compiled %v, want %v", what, m.program.jit_body != nil, want_jit, loc = loc)
	}
	ra := cjit_make_run(m, block, buf_words, imgs, seed, init, textures)
	rb := cjit_clone_run(ra)
	run_compute(&m.program, ra.push[:m.push.size], groups, temp_scratch(), ra.opts, first_group, group_count)
	cjit_interp(&m.program, rb.push[:m.push.size], groups, rb.opts, first_group, group_count)
	return cjit_expect_same(t, what, ra, rb, words_same, loc)
}

@(private = "file")
cjit_compile :: proc(t: ^testing.T, src: string, loc := #caller_location) -> (^Module, bool) {
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute})
	if !ok {
		testing.expectf(t, false, "compile failed:\n%s\n%s", format_errors(errs, context.temp_allocator), src, loc = loc)
		destroy(m)
		return nil, false
	}
	return m, true
}

@(private = "file")
cjit_set_u32 :: proc(m: ^Module, block: []u8, name: string, v: u32, index := 0) {
	if f, ok := find_push_field(m, name); ok {
		(^u32)(&block[f.offset + index * 4])^ = v
		return
	}
	u, ok := find_uniform(m, name)
	if ok {
		(^u32)(&block[u.offset + index * u.stride])^ = v
	}
}

// Which compute programs run in the JIT: a workgroup of at most 8 invocations
// always (one batch, the interpreter's order), larger ones only without
// barrier() and atomics; and the image-size rule that keeps a dispatch on the
// interpreter.
@(test)
test_compute_jit_eligibility :: proc(t: ^testing.T) {
	Case :: struct {
		size: string,
		body: string,
		jit:  bool,
	}
	cases := [?]Case {
		{"local_size_x = 64", "o.w[gl_LocalInvocationIndex] = 1u;", true},
		{"local_size_x = 9", "o.w[gl_LocalInvocationIndex] = 1u;", true},
		{"local_size_x = 9", "s[gl_LocalInvocationIndex] = 1u; barrier(); o.w[0] = s[1];", false},
		{"local_size_x = 9", "atomicAdd(o.w[0], 1u);", false},
		{"local_size_x = 9", "atomicAdd(s[0], 1u); o.w[0] = s[0];", false},
		{"local_size_x = 8", "s[gl_LocalInvocationIndex] = 1u; barrier(); o.w[0] = atomicAdd(s[1], 2u);", true},
		{"local_size_x = 2, local_size_y = 2, local_size_z = 2", "atomicAdd(o.w[0], 1u); barrier();", true},
		{"local_size_x = 3, local_size_y = 3", "atomicAdd(o.w[0], 1u);", false},
		{"local_size_x = 1", "barrier(); o.w[0] = atomicExchange(s[2], 1u);", true},
		// memoryBarrier* alone are not barrier().
		{"local_size_x = 16", "memoryBarrierShared(); memoryBarrierBuffer(); o.w[gl_LocalInvocationIndex] = 1u;", true},
	}
	for c in cases {
		src := fmt.tprintf("#version 310 es\nlayout(%s) in;\npush O {{ uint* w; }} o;\nshared uint s[16];\nvoid main() {{ %s }}\n", c.size, c.body)
		m, ok := cjit_compile(t, src)
		if !ok {
			continue
		}
		if cjit_available() {
			testing.expectf(t, (m.program.jit_body != nil) == c.jit, "%s / %s: jit %v, want %v", c.size, c.body, m.program.jit_body != nil, c.jit)
		} else {
			testing.expect(t, m.program.jit_body == nil)
		}
		destroy(m)
	}

	// Texel byte offsets must fit the gathers' signed 32-bit indices: up to
	// 2^31 bytes from the start of the data, nothing is read.
	big := ([^]u8)(uintptr(64))
	fit := [?]Storage_Image {
		{data = big[:1 << 31], width = 1 << 14, height = 1 << 15, format = .R32ui},               // exactly 2^31 bytes
		{data = big[:1 << 31], width = 0, height = 1 << 20, format = .Rgba32f},                    // empty
		{data = big[:(1 << 31) - 4], width = 4, height = 1 << 27, stride = 16, format = .Rgba8},  // 2^31 - 4 + 4
	}
	testing.expect(t, images_fit_i32(fit[:]))
	over := [?]Storage_Image {
		{data = big[:(1 << 31) + 4], width = (1 << 14) + 1, height = 1 << 15, stride = (1 << 16) + 4, format = .R32ui},
		{data = big[:(1 << 31) + 16], width = 1, height = (1 << 27) + 1, format = .Rgba32f},
		{data = big[:(1 << 31) + 1], width = 1, height = 2, stride = 1 << 31, format = .R32f},
	}
	for im in over {
		one := [1]Storage_Image{im}
		testing.expectf(t, !images_fit_i32(one[:]), "%v fits", im)
	}
}

// Every workgroup shape (1 to 1024 invocations, partial last batches, 1 to 3
// dimensions) and the built-ins, over several workgroups and sub-ranges of the
// dispatch: lanes past the workgroup in its last batch write nothing (each
// workgroup's region has room for them).
@(test)
test_compute_jit_workgroup_shapes :: proc(t: ^testing.T) {
	shapes := [?][3]int{{1, 1, 1}, {3, 1, 1}, {7, 1, 1}, {8, 1, 1}, {9, 1, 1}, {5, 3, 1}, {4, 3, 2}, {13, 3, 2}, {65, 1, 1}, {12, 8, 1}, {2, 2, 17}, {32, 32, 1}}
	for sh in shapes {
		src := fmt.tprintf(`#version 310 es
layout(local_size_x = %d, local_size_y = %d, local_size_z = %d) in;
push O {{ uint* w; }} o;
void main() {{
    uint wg = (gl_WorkGroupID.z * gl_NumWorkGroups.y + gl_WorkGroupID.y) * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint n = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint base = (wg * (n + 16u) + gl_LocalInvocationIndex) * 6u;
    o.w[base] = gl_GlobalInvocationID.x | (gl_GlobalInvocationID.y << 11u) | (gl_GlobalInvocationID.z << 22u);
    o.w[base + 1u] = gl_LocalInvocationID.x | (gl_LocalInvocationID.y << 11u) | (gl_LocalInvocationID.z << 22u);
    o.w[base + 2u] = gl_LocalInvocationIndex;
    o.w[base + 3u] = gl_WorkGroupID.x | (gl_WorkGroupID.y << 11u) | (gl_WorkGroupID.z << 22u);
    o.w[base + 4u] = gl_NumWorkGroups.x | (gl_NumWorkGroups.y << 11u) | (gl_NumWorkGroups.z << 22u);
    o.w[base + 5u] = wg;
}}
`, sh.x, sh.y, sh.z)
		m, ok := cjit_compile(t, src)
		if !ok {
			continue
		}
		defer destroy(m)
		n := sh.x * sh.y * sh.z
		groups := [3]int{3, 2, 2}
		words := 12 * (n + 16) * 6
		what := fmt.tprintf("shape %v", sh)
		cjit_compare(t, what, m, nil, groups, {words})
		cjit_compare(t, what, m, nil, groups, {words}, first_group = 5, group_count = 4)
		cjit_compare(t, what, m, nil, groups, {words}, first_group = 11, group_count = 9)
		cjit_compare(t, what, m, nil, {1, 1, 1}, {words})
	}
}

// Storage buffer stores and read-backs of 1 to 4 words per element and of
// struct fields, in the first four buffers (inline code) and past them
// (helpers): indices at and past the end, straddling it, wrapping 2^32, one
// word from many lanes of one store (the last lane's write stays), divergent
// lanes and a partial batch. Lanes of a workgroup never touch a word another
// store writes (that order differs, as on GPUs).
@(test)
test_compute_jit_buffer_stores :: proc(t: ^testing.T) {
	srcs := [?]string {
		`#version 310 es
layout(local_size_x = 12) in;
push P {
    readonly uint* idx;
    uint* w0;
    uvec2* v1;
    vec3* v2;
    uint* w3;
    uvec2* v4;
    uint uMode;
} p;
void main() {
    uint i = gl_LocalInvocationIndex;
    uint g = gl_GlobalInvocationID.x;
    uint j = p.idx[(g + p.uMode * 5u) % 24u];
    if ((i & 3u) != 3u) {
        p.w0[j] = g * 3u + 1u;
    }
    p.v1[j] = uvec2(g, g ^ 0xabcdu);
    p.v2[j] = vec3(float(g), -0.0, uintBitsToFloat(0x7fc00001u + g));
    if (i > 7u) {
        p.v4[j + 1u].y = g + 100u;
    }
    p.v4[5].x = g;
    p.w3[g] = g * 7u;
    p.w3[g] += p.idx[g % 24u] + p.w3[g];
}
`,
		`#version 310 es
layout(local_size_x = 12) in;
struct S { uint a; vec2 b; uvec3 c; };
push P {
    readonly uint* idx;
    vec4* v0;
    S* s1;
    uint* w2;
    uint* w3;
    uvec2* v4;
    vec4* v5;
    uint uMode;
} p;
void main() {
    uint i = gl_LocalInvocationIndex;
    uint g = gl_GlobalInvocationID.x;
    uint j = p.idx[(g + p.uMode * 5u) % 24u];
    p.v0[j] = vec4(float(g), float(i), -1.5, float(j));
    p.s1[j].c.y = g;
    p.s1[j].b = vec2(float(g) * 0.5);
    p.s1[j].a = j;
    p.v4[j] = uvec2(g, j);
    p.v5[j] = vec4(float(g));
    if ((i & 1u) == 0u) {
        p.w3[j] = g;
    }
    p.v5[g + 60u].zw = vec2(float(i), 2.0);
    p.w2[g] = floatBitsToUint(p.v5[g + 60u].z) + p.w2[g];
}
`,
	}
	sizes := [2][]int{{24, 41, 18, 4 * 9 + 2, 12 * 5, 2 * 9 + 1}, {24, 4 * 9 + 2, 8 * 9 + 3, 12 * 5, 23, 2 * 9 + 1, 4 * 100 + 3}}
	for src, si in srcs {
		m, ok := cjit_compile(t, src)
		if !ok {
			continue
		}
		defer destroy(m)
		block := alloc_block(max(m.push.size, 16))
		init := proc(bi: int, words: []u32) {
			if bi == 0 {
				table := [24]u32{0, 1, 2, 8, 9, 10, 11, 40, 41, 42, 0xffff_ffff, 0xffff_fffe, 0x7fff_ffff, 0x8000_0000, 0x4000_0000, 3, 3, 3, 5, 7, 17, 18, 22, 4}
				copy(words, table[:])
			}
		}
		for mode in u32(0) ..< 5 {
			cjit_set_u32(m, block, "uMode", mode)
			cjit_compare(t, fmt.tprintf("buffers %d mode %d", si, mode), m, block, {5, 1, 1}, sizes[si], seed = 7 + mode, init = init)
		}
	}
}

// Every storage image format, loaded and stored in and out of bounds (negative,
// at and past the edges, far out), with row padding, an empty image, rgba8
// rounding edges and NaN, infinities and signed zeros, imageSize, over a
// partial batch.
@(test)
test_compute_jit_images :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 8, local_size_y = 3) in;
push P {
    layout(rgba8) image2D i8;
    layout(rgba16f) image2D i16;
    layout(rgba8) writeonly image2D o8;
    layout(rgba16f) writeonly image2D o16;
    layout(rgba8) writeonly image2D e0;
    readonly vec4* vals;
    uvec4* o;
    ivec2 uOff;
} p;
vec4 load_ro(readonly image2D im, ivec2 q) { return imageLoad(im, q); }
void main() {
    ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    uint k = gl_GlobalInvocationID.y * 24u + gl_GlobalInvocationID.x;
    ivec2 q = ivec2(g.x * 3 - 7, g.y * 2 - 3) + p.uOff;
    vec4 v = p.vals[k % 61u];
    p.o[k * 8u] = floatBitsToUint(load_ro(p.i8, q));
    p.o[k * 8u + 1u] = floatBitsToUint(imageLoad(p.i16, q));
    p.o[k * 8u + 2u] = floatBitsToUint(imageLoad(p.i16, q.yx).wzyx);
    p.o[k * 8u + 3u] = floatBitsToUint(imageLoad(p.i8, q)) ^ floatBitsToUint(imageLoad(p.i16, q));
    p.o[k * 8u + 4u] = uvec4(imageSize(p.i8), imageSize(p.o16)) ^ uvec4(imageSize(p.e0), imageSize(p.o8));
    imageStore(p.i8, q, v.zyxw);
    imageStore(p.i16, q.yx, v * 0.5);
    if ((k & 3u) != 1u) {
        imageStore(p.o8, q, v);
    }
    imageStore(p.o8, ivec2(g.x / 2, 5), v.wxyz);
    imageStore(p.o16, q, v * 3.0);
    imageStore(p.e0, q, v);
    p.o[k * 8u + 5u] = floatBitsToUint(imageLoad(p.i8, q)) ^ floatBitsToUint(imageLoad(p.i16, q.yx));
}
`
	m, ok := cjit_compile(t, src)
	if !ok {
		return
	}
	defer destroy(m)
	// Handle order: push declaration order (i8, i16, o8, o16, e0).
	imgs := [?]Cjit_Image {
		{11, 7, 0, .Rgba8},
		{9, 6, 9 * 8 + 24, .Rgba16f},
		{12, 8, 12 * 4 + 8, .Rgba8},
		{12, 9, 0, .Rgba16f},
		{0, 0, 0, .Rgba8},
	}
	init := proc(bi: int, words: []u32) {
		if bi != 0 {
			return
		}
		edges := [?]f32 {
			0, -0.0, 1, -1, 0.5, 2, math.inf_f32(1), math.inf_f32(-1), math.nan_f32(), 0.5 / 255, 1.5 / 255, 254.5 / 255,
			127.5 / 255, 0.99999994, 1.0000001, 0.0019607842, 0.0019607845, 65504, 65520, 1e-8, -1e-8, 6.1e-5, 3e-8, 0.33333334,
		}
		for &w, i in words {
			if i % 3 != 2 {
				w = transmute(u32)edges[(i * 7) % len(edges)]
			} else {
				w = transmute(u32)(f32(i % 256) / 255 + f32(i % 3) * 0.0019607843)
			}
		}
	}
	block := alloc_block(max(m.push.size, 16))
	offs := [?][2]i32{{0, 0}, {2, 1}, {-3, 4}, {7, -2}, {-20, -20}, {1 << 30, 0}, {0, -(1 << 30)}}
	for off, oi in offs {
		set_push_raw(m, block, "uOff", off)
		cjit_compare(t, fmt.tprintf("images off %v", off), m, block, {3, 2, 1}, {61 * 4, 48 * 8 * 4}, imgs[:], seed = 11 + u32(oi), init = init)
	}
}

// Storage-image rgba8 loads in the JIT divide by 255 instead of reading
// UNORM8_TO_F32: the same for every byte.
@(test)
test_jit_image_load_rgba8_lut :: proc(t: ^testing.T) {
	for b in 0 ..< 256 {
		testing.expectf(t, f32(b) / 255 == UNORM8_TO_F32[b], "byte %d: %v vs %v", b, f32(b) / 255, UNORM8_TO_F32[b])
	}
	src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push P {
    layout(rgba8) image2D src;
    uvec4* w;
} p;
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    p.w[pos.y * 8 + pos.x] = floatBitsToUint(imageLoad(p.src, pos));
}
`
	m, ok := cjit_compile(t, src)
	if !ok {
		return
	}
	defer destroy(m)
	init_px := make([]u8, 8 * 8 * 4, context.temp_allocator)
	for &b, i in init_px {
		b = u8(i)
	}
	ra := cjit_make_run(m, nil, {8 * 8 * 4}, {{8, 8, 0, .Rgba8}}, 3)
	copy(ra.imgs[0], init_px)
	run_compute(&m.program, ra.push[:m.push.size], {1, 1, 1}, temp_scratch(), ra.opts)
	for i in 0 ..< 256 {
		testing.expectf(t, ra.bufs[0][i] == transmute(u32)UNORM8_TO_F32[i], "byte %d: %08x", i, ra.bufs[0][i])
	}
}

// Shared memory without barrier(): per-invocation elements of arrays, vectors
// and structs, dynamic indices (clamped reads past the end), and the zeroing at
// every workgroup, over many workgroups and a partial batch.
@(test)
test_compute_jit_shared_no_barrier :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 20) in;
struct P { vec2 a; uint b[3]; };
shared uint sa[64];
shared vec4 sv[24];
shared P sp[20];
push B {
    uint* w;
    readonly uint* v;
} p;
void main() {
    uint i = gl_LocalInvocationIndex;
    uint wg = gl_WorkGroupID.x;
    uint base = (wg * 20u + i) * 8u;
    uint before = sa[i] + sa[i + 20u] + floatBitsToUint(sv[i].w) + sp[i].b[2];
    sa[i] = p.v[(wg + i) % 32u];
    sa[i + 40u] = i * 3u;
    sv[i] = vec4(float(i), float(wg), 0.5, -2.0);
    sv[i].y += 1.0;
    sv[i][int(i % 4u)] = 9.0;
    sp[i].a = vec2(float(i));
    sp[i].b[i % 3u] = wg + 7u;
    uint d = p.v[i] % 80u;
    p.w[base] = before;
    p.w[base + 1u] = sa[i] + sa[i + 40u];
    p.w[base + 2u] = sa[60u + (d & 7u)];
    p.w[base + 3u] = floatBitsToUint(sv[i].x + sv[i].y + sv[i].z + sv[i].w);
    p.w[base + 4u] = sp[i].b[0] + sp[i].b[1] * 3u + sp[i].b[2] * 5u + floatBitsToUint(sp[i].a.y);
    p.w[base + 5u] = floatBitsToUint(sv[23u].x) + sa[63u] + sp[i].b[d % 3u];
    p.w[base + 6u] = sa[max(d, 60u)];
}
`
	m, ok := cjit_compile(t, src)
	if !ok {
		return
	}
	defer destroy(m)
	cjit_compare(t, "shared", m, nil, {7, 1, 1}, {7 * 20 * 8, 32})
}

// A workgroup of at most 8 invocations is one batch, so barrier(), atomics on
// shared memory and buffers (returned values, exchanges, compare-and-swap
// loops) and unsynchronized shared writes come out as in the interpreter.
@(test)
test_compute_jit_small_workgroups :: proc(t: ^testing.T) {
	for lx in ([?]int{1, 3, 7, 8}) {
		src := fmt.tprintf(`#version 310 es
layout(local_size_x = %d) in;
shared uint s[16];
shared int si;
push P {{
    uint* wo;
    uint* wa;
}} p;
void main() {{
    uint i = gl_LocalInvocationIndex;
    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint base = wg * 32u + i * 4u;
    s[i] = i * 3u + 1u;
    s[15] = i;
    barrier();
    uint old = atomicAdd(s[14], i + 1u);
    uint ex = atomicExchange(s[0], i + 100u);
    uint cs = atomicCompSwap(s[1], 4u, i + 200u);
    int mn = atomicMin(si, -int(i) * 7);
    uint ob = atomicAdd(p.wa[wg & 3u], 1u);
    uint om = atomicMax(p.wa[4], i * 5u + wg);
    uint expect = p.wa[5];
    for (int it = 0; it < 16; ++it) {{
        uint got = atomicCompSwap(p.wa[5], expect, expect * 3u + i);
        if (got == expect) {{
            break;
        }}
        expect = got;
    }}
    barrier();
    p.wo[base] = old | (ex << 8u) | (cs << 16u);
    p.wo[base + 1u] = uint(mn) ^ ob ^ (om << 4u);
    p.wo[base + 2u] = s[15] + s[14] * 3u + s[0] * 5u + s[1] * 7u;
    p.wo[base + 3u] = s[(i + 1u) %% uint(%d)];
}}
`, lx, lx)
		m, ok := cjit_compile(t, src)
		if !ok {
			continue
		}
		defer destroy(m)
		cjit_compare(t, fmt.tprintf("small %d", lx), m, nil, {5, 3, 1}, {15 * 32 + 8, 16})
		cjit_compare(t, fmt.tprintf("small %d range", lx), m, nil, {5, 3, 1}, {15 * 32 + 8, 16}, first_group = 4, group_count = 6)
	}
	// testdata shaders with barrier() and atomics at 4 invocations.
	for name in ([?]string{"probe_old", "probe_eval"}) {
		data, err := os.read_entire_file(fmt.tprintf("testdata/%s.comp", name), context.temp_allocator)
		if !testing.expectf(t, err == nil, "read %s", name) {
			continue
		}
		m, ok := cjit_compile(t, string(data))
		if !ok {
			continue
		}
		defer destroy(m)
		cjit_compare(t, name, m, nil, {4, 3, 2}, {4096})
	}
}

// Divergent control flow inside compute: loops with per-lane trip counts,
// continue and break, early returns, switch, ?:, dynamically indexed local
// arrays (one index for every lane and per-lane indices), round() at its
// edges, and sampler callbacks only for running lanes.
@(test)
test_compute_jit_divergent :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 16) in;
push P {
    readonly float* f;
    uint* w;
    texture2D tex;
    sampler smp;
    uint uSel;
} p;
void main() {
    uint g = gl_GlobalInvocationID.x;
    float x = p.f[g % 40u];
    uint arr[5] = uint[5](1u, 2u, 3u, 4u, 5u);
    vec2 pts[3] = vec2[3](vec2(0.0), vec2(1.0), vec2(2.0));
    for (int k = 0; k < int(g % 7u); ++k) {
        if (k == 3 && (g & 1u) == 1u) {
            continue;
        }
        arr[k % 5] += uint(k) * g;
        arr[(g + uint(k)) % 5u] ^= 7u;
        pts[k % 3].y += float(k);
        if (g % 11u == uint(k)) {
            break;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if ((g + uint(k)) % 3u == 0u) {
            arr[k] = g * 16u + uint(k);
        }
        if ((g & 2u) == 0u) {
            arr[int(p.uSel % 5u)] += 1000u;
        }
    }
    if (g == 13u || g == 29u) {
        return;
    }
    uint base = g * 12u;
    switch (int(g % 4u)) {
    case 0:
        p.w[base] = 10u;
        break;
    case 1:
        p.w[base] = arr[g % 5u];
    case 2:
        p.w[base + 1u] = 30u;
        break;
    default:
        p.w[base] = (g & 8u) != 0u ? 40u : 41u;
    }
    p.w[base + 2u] = floatBitsToUint(round(x));
    p.w[base + 3u] = floatBitsToUint(round(-x * 3.0));
    for (int i = 0; i < 5; ++i) {
        p.w[base + 4u + uint(i)] = arr[i];
    }
    p.w[base + 9u] = floatBitsToUint(pts[g % 3u].y + pts[0].y);
    if ((g % 3u) == 1u) {
        vec4 c = textureLod(p.tex, p.smp, vec2(x, 0.25), 0.0) + texelFetch(p.tex, ivec2(int(g), 1), 0);
        p.w[base + 10u] = floatBitsToUint(c.x + c.y * 2.0);
    }
}
`
	m, ok := cjit_compile(t, src)
	if !ok {
		return
	}
	defer destroy(m)
	init := proc(bi: int, words: []u32) {
		if bi != 0 {
			return
		}
		edges := [?]f32 {
			0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.49999997, -0.49999997, 0.50000006, 8388607.5, -8388607.5, 8388608, 16777217,
			0.3, -0.3, 0.7, -0.7, 1e-40, -1e-40, math.inf_f32(1), math.inf_f32(-1), math.nan_f32(), 1.4999999, 2.4999998, 1e30,
			-3.5, 4.5, 0.16666667, 1.8333333, 0.8333333, -0.16666667, 2147483648, 0.25, 0.75, 1.25, 3.4e38, -1.75, 12.5,
		}
		for &w, i in words {
			w = transmute(u32)edges[i % len(edges)]
		}
	}
	texs := [1]Channel_Image{make_uv_channel(16, 4, 0)}
	block := alloc_block(max(m.push.size, 16))
	cjit_set_u32(m, block, "uSel", 8)
	cjit_compare(t, "divergent", m, block, {5, 1, 1}, {40, 5 * 16 * 12}, seed = 5, init = init, textures = texs[:])
}

// Whole-element stores at a dynamic index into local arrays of vec2, vec4,
// mat2 (the Store_Dyn paths of 2 and 4 slots), mat3 and a 6-slot struct (more
// than 4 slots), shared by the compute and fragment tests below: at an index
// every lane shares (`u`, a uniform), at one per lane (`v`), at one shared by
// each batch of 8 lanes but not by the workgroup (`w`), and all three under a
// branch that leaves lanes off (`cond`). `x` is a vec4 that differs per lane.
@(private = "file")
STORE_DYN_BODY :: `
    vec2 a2[3] = vec2[3](vec2(1.0, 2.0), vec2(3.0, 4.0), vec2(5.0, 6.0));
    vec4 a4[3] = vec4[3](vec4(1.0, 2.0, 3.0, 4.0), vec4(5.0, 6.0, 7.0, 8.0), vec4(9.0, 10.0, 11.0, 12.0));
    mat2 m2[3] = mat2[3](mat2(1.0, 2.0, 3.0, 4.0), mat2(5.0, 6.0, 7.0, 8.0), mat2(9.0, 10.0, 11.0, 12.0));
    mat3 m3[2] = mat3[2](mat3(1.0), mat3(2.0));
    S s[3] = S[3](S(vec3(1.0, 2.0, 3.0), vec2(4.0, 5.0), 6.0), S(vec3(7.0, 8.0, 9.0), vec2(10.0, 11.0), 12.0), S(vec3(13.0), vec2(14.0), 15.0));
    a2[u % 3u] = x.yx;
    a4[(u + 1u) % 3u] = x.wzxy;
    m2[(u + 2u) % 3u] = mat2(x.z, x.w, x.x, x.y);
    m3[u % 2u] = mat3(x.xyz, x.yzw, x.wxy + 1.0);
    s[(u + 1u) % 3u] = S(x.zyx, x.ww, x.x - x.y);
    a2[(v + 1u) % 3u] = x.zw * 2.0;
    a4[(v + 2u) % 3u] = x * 3.0;
    m2[v % 3u] = mat2(x.w, x.z, x.y, x.x);
    m3[(v + 1u) % 2u] = mat3(x.w);
    s[v % 3u] = S(x.yyy, x.zx, x.w);
    a2[(w + 2u) % 3u] = x.xw - 4.0;
    a4[w % 3u] = x.zxyw + 5.0;
    m2[(w + 1u) % 3u] = mat2(x.y * 0.5, x.x, x.z * 0.5, x.w);
    m3[w % 2u] = mat3(x.wzy, x.xxy, x.zzw);
    s[(w + 2u) % 3u] = S(x.wxz, x.yw, x.z + 6.0);
    if (cond) {
        a2[(u + 2u) % 3u] = x.zx + 0.5;
        a4[u % 3u] = x.yzwx - 1.0;
        m2[u % 3u] = mat2(x.x + 3.0);
        m3[(u + 1u) % 2u] = mat3(x.zyx, x.xzy, x.wwz);
        s[(u + 2u) % 3u] = S(x.www, x.yz, x.z * 3.0);
        a2[v % 3u] = x.wy;
        a4[(v + 1u) % 3u] = -x;
        m2[(v + 2u) % 3u] = mat2(x.y, x.x, x.w, x.z);
        m3[v % 2u] = mat3(x.y - 2.0);
        s[(v + 1u) % 3u] = S(x.xzw, x.yy, -x.z);
        a2[(w + 1u) % 3u] = x.yz * 7.0;
        a4[(w + 2u) % 3u] = x.wwxy;
        m2[w % 3u] = mat2(x.z, x.z + 1.0, x.x, x.y);
        m3[(w + 1u) % 2u] = mat3(x.x * 9.0);
        s[w % 3u] = S(x.yxw, x.zz, x.w - 8.0);
    }
`

// The 66 floats of STORE_DYN_BODY's arrays, read at constant indexes.
@(private = "file")
store_dyn_reads :: proc() -> [dynamic]string {
	r := make([dynamic]string, context.temp_allocator)
	for i in 0 ..< 3 {
		for c in ([?]string{"x", "y"}) {append(&r, fmt.tprintf("a2[%d].%s", i, c))}
	}
	for i in 0 ..< 3 {
		for c in ([?]string{"x", "y", "z", "w"}) {append(&r, fmt.tprintf("a4[%d].%s", i, c))}
	}
	for i in 0 ..< 3 {
		for c in 0 ..< 2 {
			for k in 0 ..< 2 {append(&r, fmt.tprintf("m2[%d][%d][%d]", i, c, k))}
		}
	}
	for i in 0 ..< 2 {
		for c in 0 ..< 3 {
			for k in 0 ..< 3 {append(&r, fmt.tprintf("m3[%d][%d][%d]", i, c, k))}
		}
	}
	for i in 0 ..< 3 {
		for f in ([?]string{"a.x", "a.y", "a.z", "b.x", "b.y", "c"}) {append(&r, fmt.tprintf("s[%d].%s", i, f))}
	}
	return r
}

// Whether `p` has a whole-element Store_Dyn of each of these slot counts, so
// the tests below reach every path of emit_store_dyn.
@(private = "file")
expect_store_dyn_sizes :: proc(t: ^testing.T, what: string, p: ^Program, loc := #caller_location) {
	seen: bit_set[0 ..< 16]
	for in_ in p.code {
		if in_.op == .Store_Dyn && int(in_.n) < 16 {
			seen += {int(in_.n)}
		}
	}
	testing.expectf(t, seen >= {2, 4, 6, 9}, "%s: Store_Dyn sizes %v, want 2, 4, 6 and 9", what, seen, loc = loc)
}

// STORE_DYN_BODY in compute: 13 invocations a workgroup, so each workgroup's
// second batch has 5 running lanes; every uniform value against the
// interpreter, and a sub-range of workgroups.
@(test)
test_compute_jit_store_dyn_elements :: proc(t: ^testing.T) {
	b := strings.builder_make(context.temp_allocator)
	fmt.sbprint(&b, `#version 310 es
layout(local_size_x = 13) in;
struct S { vec3 a; vec2 b; float c; };
push P {
    readonly vec4* f;
    float* w;
    uint uSel;
} p;
void main() {
    uint g = gl_GlobalInvocationID.x;
    vec4 x = p.f[g % 37u];
    uint u = p.uSel;
    uint v = g * 7u + (g >> 2u);
    uint w = gl_LocalInvocationIndex / 8u + gl_WorkGroupID.x;
    bool cond = (g % 3u) != 1u && (g & 4u) == 0u;
`)
	fmt.sbprint(&b, STORE_DYN_BODY)
	reads := store_dyn_reads()
	for r, i in reads {
		fmt.sbprintf(&b, "    p.w[g * %du + %du] = %s;\n", len(reads), i, r)
	}
	fmt.sbprint(&b, "}\n")
	m, ok := cjit_compile(t, strings.to_string(b))
	if !ok {
		return
	}
	defer destroy(m)
	expect_store_dyn_sizes(t, "compute", &m.program)
	block := alloc_block(max(m.push.size, 16))
	for sel in 0 ..< 6 {
		cjit_set_u32(m, block, "uSel", u32(sel) * 0x9E37 + u32(sel))
		cjit_compare(t, fmt.tprintf("store_dyn sel %d", sel), m, block, {4, 1, 1}, {37 * 4, 4 * 13 * len(reads)}, seed = 3 + u32(sel))
		cjit_compare(t, fmt.tprintf("store_dyn sel %d range", sel), m, block, {4, 1, 1}, {37 * 4, 4 * 13 * len(reads)}, seed = 9 + u32(sel), first_group = 1, group_count = 2)
	}
}

// STORE_DYN_BODY in a fragment shader through run_fragment, at 1, 2, 3, 5 and
// 17 quads (an odd count leaves the last batch's second quad off), with
// helper lanes, the JIT against the interpreter bit for bit; `uPick` selects
// which 32 of the 66 floats reach the 8 outputs.
@(test)
test_frag_jit_store_dyn_elements :: proc(t: ^testing.T) {
	b := strings.builder_make(context.temp_allocator)
	fmt.sbprint(&b, `#version 310 es
precision highp float;
precision highp int;
struct S { vec3 a; vec2 b; float c; };
layout(location = 0) in vec4 vX;
uniform uint uSel;
uniform uint uPick;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;
void main() {
    vec4 x = vX;
    uint px = uint(gl_FragCoord.x);
    uint py = uint(gl_FragCoord.y);
    uint u = uSel;
    uint v = px * 5u + py * 3u;
    uint w = uSel + py / 4u;
    bool cond = (v % 3u) != 1u;
`)
	fmt.sbprint(&b, STORE_DYN_BODY)
	reads := store_dyn_reads()
	PICKS :: 3
	for pick in 0 ..< PICKS {
		fmt.sbprintf(&b, "    %sif (uPick == %du) {{\n", "" if pick == 0 else "} else ", pick)
		for o in 0 ..< 8 {
			comps: [4]string
			for c in 0 ..< 4 {
				k := pick * 32 + o * 4 + c
				comps[c] = reads[k] if k < len(reads) else "0.0"
			}
			fmt.sbprintf(&b, "        o%d = vec4(%s, %s, %s, %s);\n", o, comps[0], comps[1], comps[2], comps[3])
		}
	}
	fmt.sbprint(&b, "    }\n}\n")
	src := strings.to_string(b)
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s\n%s", format_errors(errs, context.temp_allocator), src) {
		return
	}
	expect_store_dyn_sizes(t, "fragment", &m.program)
	when JIT_ENABLED {
		if jit_ready {
			testing.expect(t, m.program.jit_body != nil)
		}
	}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil
	MAX_Q :: 17
	record := m.varying_floats
	off := -1
	for fin in m.stage_inputs {
		if fin.name == "vX" {off = fin.offset}
	}
	if !testing.expect(t, off >= 0) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	st := u32(0x1234_5679)
	for count in ([?]int{1, 2, 3, 5, MAX_Q}) {
		origin := make([][2]i32, count, context.temp_allocator)
		helpers := make([]Quad_Lanes, count, context.temp_allocator)
		varyings := make([]f32, record * count * 4, context.temp_allocator)
		for q in 0 ..< count {
			origin[q] = {i32((q * 6) % 22), i32(2 * (q / 3) + 1)}
			helpers[q] = transmute(Quad_Lanes)u8((q * 5) & 0x9)
		}
		for &f in varyings[off * count * 4:][:4 * count * 4] {
			f = f32(i32(cjit_rand(&st) % 2001) - 1000) * 0.125
		}
		for sel in 0 ..< 4 {
			for pick in 0 ..< PICKS {
				cjit_set_u32(m, block, "uSel", u32(sel * 7 + 1))
				cjit_set_u32(m, block, "uPick", u32(pick))
				tj, ti: [8][][4]f32
				for o in 0 ..< 8 {
					tj[o] = make([][4]f32, count * 4, context.temp_allocator)
					ti[o] = make([][4]f32, count * 4, context.temp_allocator)
				}
				sj := make([]Quad_Lanes, count, context.temp_allocator)
				si := make([]Quad_Lanes, count, context.temp_allocator)
				quads := Fragment_Quads{count = count, origin = origin, helpers = helpers, varyings = varyings}
				fp: Fixed_Push
				push, ro := fixed_push(&fp, m, block)
				run_fragment(&m.program, push, quads, tj[:], sj, temp_scratch(), ro)
				run_fragment(&p_int, push, quads, ti[:], si, temp_scratch(), ro)
				testing.expect(t, slice.equal(sj, si))
				for o in 0 ..< 8 {
					for px in 0 ..< count * 4 {
						if !jit_vec4_bits_eq(tj[o][px], ti[o][px]) {
							testing.expectf(t, false, "store_dyn frag quads %d sel %d pick %d out %d lane %d: jit %v interp %v", count, sel, pick, o, px, tj[o][px], ti[o][px])
							break
						}
					}
				}
			}
		}
	}
}

// rgba16f imageStore (through jit_help_image_store) under a partial execution
// mask: 7x3 invocations a workgroup, so its third batch has 5 running lanes,
// and a store only some lanes reach; the values depend on
// gl_LocalInvocationIndex, so a lane that should not store leaves a texel
// that differs from the interpreter's.
@(test)
test_compute_jit_image_store_rgba16f_masked :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 7, local_size_y = 3) in;
push P {
    layout(rgba16f) writeonly image2D oa;
    layout(rgba16f) writeonly image2D ob;
    readonly vec4* v;
} p;
void main() {
    ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    uint i = gl_LocalInvocationIndex;
    vec4 v = p.v[(uint(g.x) * 5u + uint(g.y)) % 29u] + vec4(float(i), float(i) * 0.5, -float(i), 1.0);
    imageStore(p.oa, g, v);
    if ((i % 3u) != 1u && g.y != 4) {
        imageStore(p.ob, g.yx, v.wzyx);
    }
}
`
	m, ok := cjit_compile(t, src)
	if !ok {
		return
	}
	defer destroy(m)
	imgs := [?]Cjit_Image{{14, 6, 0, .Rgba16f}, {6, 14, 6 * 8 + 8, .Rgba16f}}
	init := proc(bi: int, words: []u32) {
		for &w, i in words {
			w = transmute(u32)(f32(i % 23) * 0.375 - 3)
		}
	}
	cjit_compare(t, "rgba16f masked", m, nil, {2, 2, 1}, {29 * 4}, imgs[:], seed = 5, init = init)
	cjit_compare(t, "rgba16f masked range", m, nil, {2, 2, 1}, {29 * 4}, imgs[:], seed = 6, init = init, first_group = 1, group_count = 2)
}

// nv12.comp split across worker threads (each its own Scratch) over disjoint
// workgroup ranges: the same planes as one call and as the interpreter.
@(test)
test_compute_jit_pool :: proc(t: ^testing.T) {
	data, err := os.read_entire_file("testdata/nv12.comp", context.temp_allocator)
	if !testing.expect(t, err == nil) {
		return
	}
	m, ok := cjit_compile(t, string(data))
	if !ok {
		return
	}
	defer destroy(m)
	W, H :: 70, 38
	block := alloc_block(max(m.push.size, 16))
	set_push_raw(m, block, "ky", [4]i32{16843, 33030, 6423, 1048576})
	set_push_raw(m, block, "ku", [4]i32{-9699, -19071, 28770, 33554432})
	set_push_raw(m, block, "kv", [4]i32{28770, -24117, -4653, 255})
	set_push_raw(m, block, "size", [4]u32{W, H, 72, 72 * H})
	groups := [3]int{(72 / 8 + 7) / 8, (H / 2 + 7) / 8, 1}
	words := 72 * H * 3 / 8
	stride := W * 4 + 12
	px := make([]u8, H * stride, context.temp_allocator)
	st := u32(9)
	for &b in px {
		b = u8(cjit_rand(&st))
	}
	texs := [1]Channel_Image{{format = .Rgba8, pixels = px, width = W, height = H, stride = stride}}
	cjit_compare(t, "nv12", m, block, groups, {words}, seed = 9, textures = texs[:])

	r_one := cjit_make_run(m, block, {words}, nil, 9, textures = texs[:])
	r_pool := cjit_clone_run(r_one)
	r_interp := cjit_clone_run(r_one)
	run_compute(&m.program, r_one.push[:m.push.size], groups, temp_scratch(), r_one.opts)
	cjit_interp(&m.program, r_interp.push[:m.push.size], groups, r_interp.opts)
	Job :: struct {
		p:            ^Program,
		block:        []u8,
		groups:       [3]int,
		opts:         Run_Options,
		first, count: int,
	}
	total := groups.x * groups.y * groups.z
	THREADS :: 3
	jobs: [THREADS]Job
	threads: [THREADS]^thread.Thread
	per := (total + THREADS - 1) / THREADS
	for i in 0 ..< THREADS {
		jobs[i] = {&m.program, r_pool.push[:m.push.size], groups, r_pool.opts, i * per, per}
		threads[i] = thread.create_and_start_with_poly_data(&jobs[i], proc(j: ^Job) {
			sc: Scratch
			defer scratch_destroy(&sc)
			run_compute(j.p, j.block, j.groups, &sc, j.opts, j.first, j.count)
		})
	}
	for th in threads {
		thread.join(th)
		thread.destroy(th)
	}
	cjit_expect_same(t, "nv12 pool vs one", r_pool, r_one)
	cjit_expect_same(t, "nv12 one vs interp", r_one, r_interp)
}

// The operands of test_jit_signed_zeros: every (x, lo, hi) over signed zeros,
// ±1, NaN and the infinities, then tiny and ordinary x in [0, 1].
@(private = "file")
SZ_VALUES :: [7]u32{0x8000_0000, 0, 0xbf80_0000, 0x3f80_0000, 0x7fc0_0000, 0x7f80_0000, 0xff80_0000}
@(private = "file")
SZ_EXTRA :: [5]u32{0xb22b_cc77, 0x322b_cc77, 0x3f00_0000, 0xbf00_0000, 0x8000_0001} // -1e-8, 1e-8, 0.5, -0.5, -denormal
@(private = "file")
SZ_CASES :: 7 * 7 * 7 + len(SZ_EXTRA)
@(private = "file")
SZ_W, SZ_H :: 16, 22

@(private = "file")
sz_inputs: [SZ_W * SZ_H * 3]u32

@(private = "file")
sz_fill_inputs :: proc() {
	vals := SZ_VALUES
	extra := SZ_EXTRA
	k := 0
	for x in vals {
		for lo in vals {
			for hi in vals {
				sz_inputs[k * 3], sz_inputs[k * 3 + 1], sz_inputs[k * 3 + 2] = x, lo, hi
				k += 1
			}
		}
	}
	for x in extra {
		sz_inputs[k * 3], sz_inputs[k * 3 + 1], sz_inputs[k * 3 + 2] = x, 0, 0x3f80_0000
		k += 1
	}
}

// Twenty results per (x, lo, hi): clamp scalar, with a vector and with
// scalar bounds, with constant bounds (a NaN one too, and vectors mixing a
// NaN and a number), and the functions whose sign at -0 IEEE 754 defines.
@(private = "file")
SZ_BODY :: `
void zeros(float x, float lo, float hi, out vec4 a, out vec4 b, out vec4 c, out vec4 d, out vec4 e) {
    a = vec4(clamp(x, lo, hi), asin(x), atan(x), sinh(x));
    b = vec4(tanh(x), asinh(x), atanh(x), atan(x, 1.0));
    c = vec4(clamp(vec2(x, -x), lo, hi), clamp(vec2(lo, x), vec2(x, lo), vec2(hi, hi)));
    d = vec4(clamp(x, 0.0, 1.0), clamp(x, -0.0, 0.0), clamp(x, 0.0, hi), clamp(x, uintBitsToFloat(0x7fc00000u), hi));
    e = vec4(clamp(vec2(x), vec2(0.0, uintBitsToFloat(0x7fc00000u)), vec2(1.0)), clamp(vec2(x), vec2(uintBitsToFloat(0x7fc00000u), 0.0), vec2(hi)));
}
`

// Result k of zeros(), the JIT's a against the interpreter's b, for
// operands (x, lo, hi). The arm64 JIT's clamp is fmaxnm then fminnm
// (README), which order -0.0 below +0.0: there a clamp's result (0 and 8 to
// 19) is a64_nm's, bit for bit, and a NaN one the interpreter's NaN.
@(private = "file")
sz_same :: proc(k: int, x, lo, hi, a, b: u32) -> bool {
	when JIT_A64 {
		if k == 0 || k >= 8 {
			want := transmute(u32)sz_clamp_a64(k, transmute(f32)x, transmute(f32)lo, transmute(f32)hi)
			if want & 0x7fff_ffff > 0x7f80_0000 {
				return a == b && a & 0x7fff_ffff > 0x7f80_0000
			}
			return a == want
		}
	}
	return a == b
}

// zeros()'s clamp k as fmaxnm and fminnm compute it (a64_nm).
@(private = "file")
sz_clamp_a64 :: proc(k: int, x, lo, hi: f32) -> f32 {
	cl :: proc(v, lo, hi: f32) -> f32 {return a64_nm(a64_nm(v, lo, true), hi, false)}
	nan := transmute(f32)u32(0x7fc0_0000)
	switch k {
	case 0, 8, 11:
		return cl(x, lo, hi)
	case 9:
		return cl(-x, lo, hi)
	case 10:
		return cl(lo, x, hi)
	case 12, 16:
		return cl(x, 0, 1)
	case 13:
		return cl(x, transmute(f32)u32(0x8000_0000), 0)
	case 14, 19:
		return cl(x, 0, hi)
	case 15, 18:
		return cl(x, nan, hi)
	case 17:
		return cl(x, nan, 1)
	}
	unreachable()
}

// Word j of compute's buffer 1 is zeros()'s result j % 20 for invocation
// j / 20, whose operands lie past the input buffer (0) for j / 20 >= N.
@(private = "file")
sz_same_word :: proc(buf, word: int, a, b: u32) -> bool {
	p := word / 20
	x, lo, hi: u32
	if p < SZ_W * SZ_H {
		x, lo, hi = sz_inputs[p * 3], sz_inputs[p * 3 + 1], sz_inputs[p * 3 + 2]
	}
	return buf == 1 && sz_same(word % 20, x, lo, hi, a, b)
}

// Signed zeros, NaNs and infinities through clamp and the functions odd at 0,
// in the JIT and the interpreter alike, bit for bit, in fragment shaders (per-pixel operands from a buffer, and uniform
// ones, which run once per run) and in compute; and the results GLSL ES 3.10
// and IEEE 754 define: clamp is min(max(x, lo), hi) with max(x, y) = x < y ? y
// : x, so a bound equal to x leaves x (clamp(-0.0, 0.0, 1.0) = -0.0), and a
// NaN operand gives the other; asin, atan, sinh, tanh, asinh, atanh and
// atan(y, 1) keep -0.
@(test)
test_jit_signed_zeros :: proc(t: ^testing.T) {
	sz_fill_inputs()
	frag_src := `#version 310 es
precision highp float;
push P { readonly float* v; } p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
` + SZ_BODY + `
void main() {
    int i = int(gl_FragCoord.y) * 16 + int(gl_FragCoord.x);
    zeros(p.v[i * 3], p.v[i * 3 + 1], p.v[i * 3 + 2], o0, o1, o2, o3, o4);
}
`
	m, errs, ok := compile(frag_src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "fragment: %s", format_errors(errs, context.temp_allocator)) {
		return
	}
	N :: SZ_W * SZ_H
	tj, ti: [5][N][4]f32
	tsj := [5][][4]f32{tj[0][:], tj[1][:], tj[2][:], tj[3][:], tj[4][:]}
	tsi := [5][][4]f32{ti[0][:], ti[1][:], ti[2][:], ti[3][:], ti[4][:]}
	push_ptr, sp := span_of(sz_inputs[:])
	sps := [1]Gpu_Span{sp}
	run_targets(&m.program, mem.ptr_to_bytes(&push_ptr), SZ_W, SZ_H, tsj[:], temp_scratch(), {spans = sps[:]})
	{
		sb, si := m.program.jit_body, m.program.jit_init
		m.program.jit_body, m.program.jit_init = nil, nil
		run_targets(&m.program, mem.ptr_to_bytes(&push_ptr), SZ_W, SZ_H, tsi[:], temp_scratch(), {spans = sps[:]})
		m.program.jit_body, m.program.jit_init = sb, si
	}
	bits :: proc(r: ^[5][N][4]f32, p, k: int) -> u32 {
		return transmute(u32)r[k / 4][p][k % 4]
	}
	bad := 0
	for p in 0 ..< SZ_CASES {
		for k in 0 ..< 20 {
			a, b := bits(&tj, p, k), bits(&ti, p, k)
			if !sz_same(k, sz_inputs[p * 3], sz_inputs[p * 3 + 1], sz_inputs[p * 3 + 2], a, b) && bad < 8 {
				testing.expectf(t, false, "fragment (x, lo, hi) = (%08x, %08x, %08x) result %d: jit %08x interp %08x", sz_inputs[p * 3], sz_inputs[p * 3 + 1], sz_inputs[p * 3 + 2], k, a, b)
				bad += 1
			}
		}
	}

	// The defined results, from the interpreter (the JIT's above, arm64's clamps aside).
	Want :: struct {
		x, lo, hi: u32,
		k:         int,
		want:      u32,
	}
	NEG0, POS0, ONE, NEG1, NAN, INF :: u32(0x8000_0000), u32(0), u32(0x3f80_0000), u32(0xbf80_0000), u32(0x7fc0_0000), u32(0x7f80_0000)
	wants := [?]Want {
		{NEG0, POS0, ONE, 0, NEG0},   // clamp(-0.0, 0.0, 1.0)
		{POS0, NEG0, ONE, 0, POS0},   // clamp(0.0, -0.0, 1.0)
		{NEG0, NEG1, POS0, 0, NEG0},  // clamp(-0.0, -1.0, 0.0)
		{POS0, NEG1, NEG0, 0, POS0},  // clamp(0.0, -1.0, -0.0)
		{NEG0, POS0, POS0, 0, NEG0},  // clamp(-0.0, 0.0, 0.0)
		{NEG0, POS0, ONE, 8, NEG0},   // clamp(vec2(-0.0, 0.0), 0.0, 1.0).x
		{NEG0, POS0, ONE, 9, POS0},   // .y: -x is +0
		{NEG0, POS0, ONE, 10, POS0},  // clamp(lo = 0.0, x = -0.0, 1.0)
		{NEG0, POS0, ONE, 11, NEG0},  // clamp(x = -0.0, lo = 0.0, 1.0)
		{NAN, POS0, ONE, 0, POS0},    // clamp(NaN, 0, 1) = 0
		{ONE, NAN, NEG1, 0, NEG1},    // clamp(1, NaN, -1) = min(1, -1)
		{NEG1, POS0, NAN, 0, POS0},   // clamp(-1, 0, NaN) = max(-1, 0)
		{INF, POS0, ONE, 0, ONE},
		{NEG0, POS0, ONE, 1, NEG0},   // asin(-0.0)
		{NEG0, POS0, ONE, 2, NEG0},   // atan(-0.0)
		{NEG0, POS0, ONE, 3, NEG0},   // sinh(-0.0)
		{NEG0, POS0, ONE, 4, NEG0},   // tanh(-0.0)
		{NEG0, POS0, ONE, 5, NEG0},   // asinh(-0.0)
		{NEG0, POS0, ONE, 6, NEG0},   // atanh(-0.0)
		{NEG0, POS0, ONE, 7, NEG0},   // atan(-0.0, 1.0)
		{NEG0, POS0, ONE, 12, NEG0},  // clamp(-0.0, 0.0, 1.0), constant bounds
		{POS0, POS0, ONE, 13, POS0},  // clamp(0.0, -0.0, 0.0)
		{NEG0, POS0, ONE, 13, NEG0},  // clamp(-0.0, -0.0, 0.0)
		{NAN, POS0, ONE, 12, POS0},   // clamp(NaN, 0.0, 1.0)
		{NAN, POS0, ONE, 13, NEG0},   // clamp(NaN, -0.0, 0.0) = min(-0.0, 0.0)
		{NEG0, POS0, NEG0, 14, NEG0}, // clamp(-0.0, 0.0, -0.0)
		{NEG1, POS0, NEG0, 14, POS0}, // clamp(-1.0, 0.0, -0.0) = min(0.0, -0.0)
		{NEG1, POS0, NAN, 14, POS0},  // clamp(-1.0, 0.0, NaN) = max(-1.0, 0.0)
		{NAN, POS0, NAN, 14, POS0},   // clamp(NaN, 0.0, NaN)
		{NAN, POS0, ONE, 16, POS0},   // clamp(vec2(NaN), vec2(0.0, NaN), vec2(1.0)).x
		{NAN, POS0, ONE, 17, ONE},    // .y: NaN, then hi
		{NAN, POS0, ONE, 18, ONE},    // clamp(vec2(NaN), vec2(NaN, 0.0), vec2(hi)).x
		{NAN, POS0, ONE, 19, POS0},   // .y
		{NEG0, POS0, ONE, 16, NEG0},  // clamp(-0.0, 0.0, 1.0) in a vector
		{NEG1, NEG1, NEG1, 15, NEG1}, // clamp(-1, NaN, -1): max gives x
		{NAN, POS0, ONE, 15, ONE},    // clamp(NaN, NaN, 1.0): NaN then hi
	}
	for w in wants {
		for p in 0 ..< SZ_CASES {
			if sz_inputs[p * 3] == w.x && sz_inputs[p * 3 + 1] == w.lo && sz_inputs[p * 3 + 2] == w.hi {
				got := bits(&ti, p, w.k)
				testing.expectf(t, got == w.want, "(%08x, %08x, %08x) result %d: %08x, want %08x", w.x, w.lo, w.hi, w.k, got, w.want)
			}
		}
	}
	// sinh(-1e-8) is -1e-8 (core:math's (e^x - e^-x) / 2 gave -0.0).
	p_tiny := 7 * 7 * 7
	testing.expectf(t, bits(&ti, p_tiny, 3) == transmute(u32)f32(-1e-8), "sinh(-1e-8) = %08x", bits(&ti, p_tiny, 3))

	// Uniform operands: the work runs once per run, before the batches.
	{
		usrc := `#version 310 es
precision highp float;
uniform float ux;
uniform float ulo;
uniform float uhi;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
` + SZ_BODY + `
void main() { zeros(ux, ulo, uhi, o0, o1, o2, o3, o4); }
`
		um, uerrs, uok := compile(usrc, {profile = .Glsl, stage = .Fragment})
		defer destroy(um)
		if !testing.expectf(t, uok, "uniform: %s", format_errors(uerrs, context.temp_allocator)) {
			return
		}
		when JIT_ENABLED {
			if jit_ready {
				testing.expect(t, um.program.jit_init != nil)
			}
		}
		block := alloc_block(um.block_size)
		vals := [4]u32{NEG0, POS0, NAN, ONE}
		for x in vals {
			for lo in vals {
				for hi in vals {
					set_uniform(um, block, "ux", {transmute(f32)x})
					set_uniform(um, block, "ulo", {transmute(f32)lo})
					set_uniform(um, block, "uhi", {transmute(f32)hi})
					uj, ui: [5][4][4]f32
					usj := [5][][4]f32{uj[0][:], uj[1][:], uj[2][:], uj[3][:], uj[4][:]}
					usi := [5][][4]f32{ui[0][:], ui[1][:], ui[2][:], ui[3][:], ui[4][:]}
					fp: Fixed_Push
					push, ro := fixed_push(&fp, um, block)
					run_targets(&um.program, push, 2, 2, usj[:], temp_scratch(), ro)
					sb, si := um.program.jit_body, um.program.jit_init
					um.program.jit_body, um.program.jit_init = nil, nil
					run_targets(&um.program, push, 2, 2, usi[:], temp_scratch(), ro)
					um.program.jit_body, um.program.jit_init = sb, si
					for k in 0 ..< 20 {
						a, b := transmute(u32)uj[k / 4][3][k % 4], transmute(u32)ui[k / 4][3][k % 4]
						testing.expectf(t, sz_same(k, x, lo, hi, a, b), "uniform (%08x, %08x, %08x) result %d: jit %08x interp %08x", x, lo, hi, k, a, b)
					}
					if x == NEG0 && lo == POS0 && hi == ONE {
						testing.expectf(t, transmute(u32)ui[0][3][0] == NEG0, "uniform clamp(-0.0, 0.0, 1.0) = %08x", transmute(u32)ui[0][3][0])
					}
				}
			}
		}
	}

	// Compute: the same body over batches of 8 and a workgroup of 64.
	for size in ([2]int{8, 64}) {
		csrc := fmt.tprintf(`#version 310 es
layout(local_size_x = %d) in;
push P {{
    readonly float* v;
    vec4* w;
}} p;
%s
void main() {{
    uint tid = gl_GlobalInvocationID.x;
    vec4 a, b, c, d, e;
    zeros(p.v[tid * 3u], p.v[tid * 3u + 1u], p.v[tid * 3u + 2u], a, b, c, d, e);
    p.w[tid * 5u] = a;
    p.w[tid * 5u + 1u] = b;
    p.w[tid * 5u + 2u] = c;
    p.w[tid * 5u + 3u] = d;
    p.w[tid * 5u + 4u] = e;
}}
`, size, SZ_BODY)
		cm, cok := cjit_compile(t, csrc)
		if !cok {
			continue
		}
		init :: proc(bi: int, words: []u32) {
			if bi == 0 {
				copy(words, sz_inputs[:])
			}
		}
		cjit_compare(t, fmt.tprintf("compute signed zeros, local size %d", size), cm, nil, {N / size + 1, 1, 1}, {N * 3, (N / size + 1) * size * 20}, init = init, words_same = sz_same_word)
		destroy(cm)
	}
}

@(test)
test_jit_sampler_lane_args :: proc(t: ^testing.T) {
	COND :: "(int(gl_FragCoord.x) + int(gl_FragCoord.y) / 2) % 2 == 0"
	// A block the JIT skips in batches the interpreter runs it in (x 8-11):
	// its temporaries leave each engine's registers different, so a slot
	// the lowering reuses holds different bits in lanes that don't write it.
	SKIP :: "if (gl_FragCoord.x > 11.0) o.x += sin(gl_FragCoord.y * 1.7) + cos(gl_FragCoord.x * 0.3); "
	Case :: struct {
		name, body: string,
	}
	cases := [?]Case {
		{"temporary in a branch", "if (" + COND + ") o = textureLod(s0, gl_FragCoord.xy * 0.125, 0.5);"},
		{"implicit level in a branch", "if (" + COND + ") o = texture(s0, gl_FragCoord.xy * vec2(0.125, 0.0625) + vec2(gl_FragCoord.x * gl_FragCoord.y * 0.01, 0.0));"},
		{"after discard", "if (" + COND + ") discard; o = texture(s0, gl_FragCoord.yx * 0.1);"},
		{"texelFetch in a branch", "if (" + COND + ") o = texelFetch(s0, ivec2(gl_FragCoord.xy) / 2, 0);"},
		{"variable written before the branch", "vec2 q = gl_FragCoord.xy * 0.2; if (gl_FragCoord.x > 5.0) q += 1.0; if (" + COND + ") o = texture(s0, q);"},
		{"return value in a branch", "if (" + COND + ") o = textureLod(s0, f(gl_FragCoord.xy), 0.0);"},
		{"return value, implicit level", "if (" + COND + ") o = texture(s0, f(gl_FragCoord.xy));"},
		{"return value after discard", "if (" + COND + ") discard; o = textureLod(s0, f(gl_FragCoord.xy), 1.0);"},
		{"out parameter", "if (" + COND + ") { vec2 q; o = h(q, gl_FragCoord.xy); }"},
		{"local without an initializer", "if (" + COND + ") { vec2 uv; if (gl_FragCoord.y > 4.0) uv = gl_FragCoord.xy * 0.125; o = texture(s0, uv); }"},
		{"branching ?:", "if (" + COND + ") o = texture(s0, gl_FragCoord.y > 3.0 ? f(gl_FragCoord.xy) : gl_FragCoord.yx * 0.1);"},
		{"written declaration", "if (" + COND + ") { " + SKIP + "vec2 q = gl_FragCoord.xy * 0.1; q.y += 0.25; o = texture(s0, q); }"},
		{"local without an initializer, after a skipped block", "if (" + COND + ") { " + SKIP + "vec2 uv; if (gl_FragCoord.y > 4.0) uv = gl_FragCoord.xy * 0.125; o = texture(s0, uv); }"},
		{"returning a parameter", "if (" + COND + ") { " + SKIP + "o = texture(s0, g(gl_FragCoord.xy * 0.3)); }"},
		{"written in parameter", "if (" + COND + ") { " + SKIP + "o = texture(s0, k(gl_FragCoord.xy)); }"},
		{"inout parameter", "vec2 q = gl_FragCoord.xy * 0.1; if (" + COND + ") { " + SKIP + "o = io(q); }"},
		{"result not always returned", "if (" + COND + ") { " + SKIP + "o = texture(s0, fr(gl_FragCoord.xy)); }"},
		{"no return value", "if (" + COND + ") { " + SKIP + "o = texture(s0, nv(gl_FragCoord.xy) + gl_FragCoord.xy * 0.1); }"},
		{"switch over a declaration", `int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    int sel = (x >= 4) ? 0 : ((x == 1 && y == 0) ? 1 : 2);
    switch (sel) {
    case 0:
        vec2 uv = vec2(0.25, 0.75);
        uv += vec2(0.125);
        o = vec4(uv, 0.0, 1.0);
        break;
    case 1:
        uv = vec2(0.5, 0.5);
        o = textureLod(s0, uv, 0.0);
        break;
    default:
        break;
    }`},
	}
	im := make_uv_channel(8, 8, 0, mip_count = 3)
	im.filter = .Linear
	im.wrap = {.Repeat, .Repeat}
	for c in cases {
		src := fmt.tprintf("#version 310 es\nprecision highp float;\nuniform sampler2D s0;\nlayout(location = 0) out vec4 o;\nvec2 f(vec2 p) {{ if (p.x > 0.0) return p * 0.25; return vec2(7.0); }}\nvec4 h(out vec2 r, vec2 p) {{ if (p.y > 2.0) r = p * 0.25; return texture(s0, r); }}\nvec2 g(vec2 p) {{ return p; }}\nvec2 k(vec2 p) {{ p *= 0.2; return p; }}\nvec4 io(inout vec2 p) {{ if (p.y > 0.5) p *= 1.5; return texture(s0, p); }}\nvec2 fr(vec2 p) {{ if (p.x > 9.0) return p * 0.25; if (p.y > 12.0) return p; }}\nvec2 nv(vec2 p) {{ }}\nvoid main() {{ o = vec4(-1.0); %s }}\n", c.body)
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s: %s", c.name, format_errors(errs, context.temp_allocator)) {
			continue
		}
		sj, si := temp_scratch(), temp_scratch()
		fp: Fixed_Push
		push, ro := fixed_push(&fp, m, nil, {im})
		for wh in ([2][2]int{{16, 16}, {13, 9}}) {
			w, h := wh[0], wh[1]
			oj := make([][4]f32, w * h, context.temp_allocator)
			oi := make([][4]f32, w * h, context.temp_allocator)
			run_f32(&m.program, push, w, h, oj, sj, ro)
			run_f32_interp(&m.program, push, w, h, oi, si, ro)
			testing.expectf(t, slice.equal(slice.reinterpret([]u32, oj), slice.reinterpret([]u32, oi)), "%s / run_f32 %dx%d: results differ", c.name, w, h)
		}
		// run_fragment: 7 quads, some with helper lanes.
		{
			Q :: 7
			origins := [Q][2]i32{{0, 0}, {2, 0}, {4, 2}, {6, 6}, {10, 2}, {0, 8}, {12, 12}}
			helpers := [Q]Quad_Lanes{{}, {1}, {}, {0, 3}, {2}, {}, {1, 2, 3}}
			fq := Fragment_Quads{count = Q, origin = origins[:], helpers = helpers[:]}
			oj, oi: [Q * 4][4]f32
			tj := [1][][4]f32{oj[:]}
			ti := [1][][4]f32{oi[:]}
			shj, shi: [Q]Quad_Lanes
			run_fragment(&m.program, push, fq, tj[:], shj[:], sj, ro)
			sb, sii := m.program.jit_body, m.program.jit_init
			m.program.jit_body, m.program.jit_init = nil, nil
			run_fragment(&m.program, push, fq, ti[:], shi[:], si, ro)
			m.program.jit_body, m.program.jit_init = sb, sii
			testing.expectf(t, shj == shi, "%s / run_fragment: shaded %v and %v", c.name, shj, shi)
			for q in 0 ..< Q {
				for l in 0 ..< 4 {
					if l not_in shi[q] {
						oj[q * 4 + l], oi[q * 4 + l] = {}, {}
					}
				}
			}
			testing.expectf(t, slice.equal(slice.reinterpret([]u32, oj[:]), slice.reinterpret([]u32, oi[:])), "%s / run_fragment: results differ", c.name)
		}
	}
}

// ---- oksl's own f32 math, and canonical NaNs ---------------------------------------------

@(private = "file")
Math_Fn :: enum {Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh, Exp, Exp2, Log, Log2}

// The f64 references: libm's sin, cos, exp and pow, core:math's (FreeBSD's)
// asin, acos, atan, atan2, tanh, the inverse hyperbolics and log, and sinh
// by its series below 1, where (e^x - e^-x) / 2 cancels.
@(private = "file")
math_ref :: proc(f: Math_Fn, x: f64) -> f64 {
	switch f {
	case .Sin:   return math.sin(x)
	case .Cos:   return math.cos(x)
	case .Tan:   return math.sin(x) / math.cos(x)
	case .Asin:  return math.asin(x)
	case .Acos:  return math.acos(x)
	case .Atan:  return math.atan(x)
	case .Sinh:
		if abs(x) < 1 {
			z, term, sum := x * x, x, x
			for k in 1 ..< 30 {
				term *= z / f64(2 * k * (2 * k + 1))
				sum += term
			}
			return sum
		}
		return (math.exp(x) - math.exp(-x)) * 0.5
	case .Cosh:  return (math.exp(x) + math.exp(-x)) * 0.5
	case .Tanh:  return math.tanh(x)
	case .Asinh: return math.asinh(x)
	case .Acosh: return math.acosh(x)
	case .Atanh: return math.atanh(x)
	case .Exp:   return math.exp(x)
	case .Exp2:  return math.pow(2.0, x)
	case .Log:   return math.ln(x)
	case .Log2:  return math.ln(x) / math.LN2
	}
	return 0
}

@(private = "file")
math_new8 :: proc(f: Math_Fn, x: F8) -> F8 {
	switch f {
	case .Sin:   return fsin8(x)
	case .Cos:   return fcos8(x)
	case .Tan:   return ftan8(x)
	case .Asin:  return fasin8(x)
	case .Acos:  return facos8(x)
	case .Atan:  return fatan8(x)
	case .Sinh:  return fsinh8(x)
	case .Cosh:  return fcosh8(x)
	case .Tanh:  return ftanh8(x)
	case .Asinh: return fasinh8(x)
	case .Acosh: return facosh8(x)
	case .Atanh: return fatanh8(x)
	case .Exp:   return fexp8(x)
	case .Exp2:  return fexp28(x)
	case .Log:   return flog8(x)
	case .Log2:  return flog28(x)
	}
	return 0
}

// f at x, from lane 2 of eight whose others hold other values.
@(private = "file")
math_new :: proc(f: Math_Fn, x: f32) -> f32 {
	return (transmute([8]f32)math_new8(f, F8{0.5, -3, x, 1e30, 2, -0.25, 1e-30, 7}))[2]
}

@(private = "file")
math_lane :: proc(v: F8, i: int) -> f32 {
	return (transmute([8]f32)v)[i]
}

// |got - ref| in f32 ulps at ref (2^-149 below 2^-126). A NaN, an infinity or
// a zero where the reference has none (or the other sign): +inf, but for an
// overflow to inf, taken as 2^128, an ulp past f32's largest.
@(private = "file")
math_ulps :: proc(got: f32, ref: f64) -> f64 {
	if ref != ref || got != got {
		return 0 if ref != ref && got != got else math.INF_F64
	}
	if rr := f32(ref); math.is_inf(rr) || math.is_inf(got) {
		if got == rr {
			return 0
		}
		g := math.is_inf(got) ? math.copy_sign(math.ldexp(f64(1), 128), f64(got)) : f64(got)
		if math.is_inf(ref) || (g < 0) != (ref < 0) {
			return math.INF_F64
		}
		return abs(g - ref) / math.ldexp(f64(1), 104)
	}
	if ref == 0 {
		return 0 if got == 0 && math.sign_bit(got) == math.sign_bit(ref) else math.INF_F64
	}
	ulp := 1.401298464324817e-45
	if abs(ref) >= 1.1754943508222875e-38 {
		_, e := math.frexp(ref)
		ulp = math.ldexp(f64(1), e - 24)
	}
	return abs(f64(got) - ref) / ulp
}

// Values every sweep includes: zeros, subnormals, the ends, 1 and the
// points the functions' reductions and special cases turn on; f32s near a
// multiple of pi/2, below the Cody-Waite reduction's exact range and above;
// and, last, each function's worst argument over every f32 (sin, cos and
// tan on [-pi, pi], then sin and cos out to 6434 and their largest
// absolute error out to 10^5).
@(private = "file")
MATH_EDGES := [?]u32 {
	0x437c_e5f1, 0x4096_cbe4, 0x474d_246f, 0x4116_cbe4, 0x4882_665e, 0x4902_665e, 0x4943_998d, 0x484d_246f,
	0x6f79_be45, 0x50a3_e87f, 0x6ff9_be45, 0x5123_e87f, 0x6a19_76f1, 0x4955_bcba, 0x4979_5cac, 0x497d_25c7,
	0x0000_0000, 0x0000_0001, 0x007f_ffff, 0x0080_0000, 0x3380_0000, 0x3f00_0000, 0x3f3f_ffff, 0x3f40_0000,
	0x3f49_0fda, 0x3f49_0fdb, 0x3f49_0fdc, 0x3f80_0000, 0x3f7f_ffff, 0x3f80_0001, 0x3fc9_0fdb, 0x4049_0fdb,
	0x3ed4_13cd, 0x401a_827a, 0x3ef2_d78c, 0x3f00_0001, 0x42b1_7218, 0x42b1_7217, 0x42b2_0000, 0xc2ce_8ed0,
	0xc2cf_f1b5, 0xc2d0_0000, 0x4300_0000, 0x42fe_0000, 0xc315_0000, 0xc316_0000, 0x4b80_0000, 0x4b80_0001,
	0x4c00_0000, 0x5f80_0000, 0x6dbd_bb21, 0x577f_dbf3, 0x7f7f_ffff, 0x7f80_0000, 0x7fc0_0000, 0x7fa0_0001,
	0x4110_3ef2, 0x40c9_0fdb, 0x4ac9_0fdb, 0x5a00_0000, 0x48fe_178e,
	0x4016_1d7d, 0x4017_7a4b, 0x4017_0095, 0x3dfe_4f65, 0x3f64_151f, 0x3f88_439e, 0x3dfd_ef32, 0x4076_ff6d,
	0x3d7f_b0d7, 0x3eb5_1d75, 0x3f80_3f39, 0x3e4c_3066, 0x41d5_decd, 0x3f0c_b2fa, 0x3fa1_a758, 0x3fb4_5525,
	0x445a_4f36, 0x41d3_9e9d, 0x47b8_4c70, 0x47c0_5a1c,
}

// Every pattern of the narrow regions where a function is steepest, its
// reduction cancels or its polynomial errs most, which a strided sweep
// steps over: [1 - 2^-10, 1 + 2^-10] (asin and acos at 1, log, log2 and
// acosh just above it, atanh), pi/2 +- 2^-10 (tan's pole), and 2^15
// patterns either side of sqrt(2)/2 and sqrt(2), the ends of log's reduced
// interval, where log cancels on one side.
@(private = "file")
MATH_DENSE := [?][2]u32{{0x3f7f_c000, 0x3f80_2000}, {0x3fc8_ffdb, 0x3fc9_1fdb}, {0x3f34_84f3, 0x3f35_84f3}, {0x3fb4_84f3, 0x3fb5_84f3}}

// oksl's f32 math (vm_math.odin) against f64 references, over a sample
// (every 4096th f32 bit pattern of each sign, subnormals to infinity, and
// every pattern of MATH_DENSE's regions) and MATH_EDGES: within MATH_ULP
// (sin, cos and tan on [-pi, pi]), sin and cos within MATH_TRIG_FAR out to
// 6434 and MATH_TRIG_ABS absolute out to 10^5, and NaNs, infinities and
// zeros' signs as the reference has them everywhere (overflow within half
// an ulp of f32's largest either way); pow and atan(y, x) over a grid of
// every 2^22nd pattern of each sign by itself, and MATH_POW_PAIRS and
// MATH_ATAN2_PAIRS, atan2 within MATH_ATAN2_ULP and pow within 1.5 +
// MATH_POW_T * |y log2 x| ulp (its error is log2's, times y), and C99's
// rules for both at zeros and infinities. The kernels give the same bits
// on every target, so the sample's and the grid's own largest errors are
// bounded too, by MATH_SAMPLE_ULP and MATH_GRID within MATH_DRIFT of what
// they are: a change to a kernel shows even where it stays within its
// bound. Logs each function's largest errors.
@(test)
test_math_ulp :: proc(t: ^testing.T) {
	xs := make([dynamic]f32, context.temp_allocator)
	for b: u32 = 0; b <= 0x7f80_0000; b += 4096 {
		append(&xs, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
	}
	for r in MATH_DENSE {
		for b := r[0]; b <= r[1]; b += 1 {
			append(&xs, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
		}
	}
	n_sample := len(xs)
	for b in MATH_EDGES {
		append(&xs, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
	}
	for len(xs) % 8 != 0 {
		append(&xs, 1)
	}
	for f in Math_Fn {
		trig := f == .Sin || f == .Cos || f == .Tan
		worst, worst_x, sample, far, far_x, worst_abs, worst_abs_x := 0.0, f32(0), 0.0, 0.0, f32(0), 0.0, f32(0)
		for i := 0; i < len(xs); i += 8 {
			got := transmute([8]f32)math_new8(f, intrinsics.unaligned_load((^F8)(&xs[i])))
			for k in 0 ..< 8 {
				x := xs[i + k]
				ref := math_ref(f, f64(x))
				e := math_ulps(got[k], ref)
				if !trig || abs(x) <= math.PI || math.is_inf(e) {
					if e > worst {
						worst, worst_x = e, x
					}
					if i + k < n_sample {
						sample = max(sample, e)
					}
				}
				if (f == .Sin || f == .Cos) && abs(x) <= 6434 && e > far {
					far, far_x = e, x
				}
				if (f == .Sin || f == .Cos) && abs(x) <= 1e5 && abs(f64(got[k]) - ref) > worst_abs {
					worst_abs, worst_abs_x = abs(f64(got[k]) - ref), x
				}
			}
		}
		log.infof("%v: %.4f ulp at %v (0x%08x); the sample %.4f", f, worst, worst_x, transmute(u32)worst_x, sample)
		testing.expectf(t, worst <= MATH_ULP[f], "%v: %.4f ulp at %v (0x%08x)", f, worst, worst_x, transmute(u32)worst_x)
		testing.expectf(t, sample <= MATH_SAMPLE_ULP[f] + MATH_DRIFT, "%v: the sample's largest error %.4f ulp, was %.4f", f, sample, MATH_SAMPLE_ULP[f])
		if f == .Sin || f == .Cos {
			log.infof("%v: %.4f ulp out to 6434, at %v; %.3g absolute out to 1e5, at %v", f, far, far_x, worst_abs, worst_abs_x)
			testing.expectf(t, far <= MATH_TRIG_FAR, "%v: %.4f ulp at %v", f, far, far_x)
			testing.expectf(t, worst_abs <= MATH_TRIG_ABS, "%v: %.3g absolute at %v", f, worst_abs, worst_abs_x)
		}
	}
	grid := make([dynamic]f32, context.temp_allocator)
	for b: u32 = 0; b <= 0x7f80_0000; b += 1 << 22 {
		append(&grid, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
	}
	for v in ([]f32{1, -1, 2, -2, 0.5, -0.5, 3, -3, 1e-45, 16777216, 16777218, 8388609, -8388609, 10, 0.1, 1.0000001, 0.99999994, math.nan_f32(), 7, -7, 2.2, 0.45454547, 32}) {
		append(&grid, v)
	}
	for len(grid) % 8 != 0 {
		append(&grid, 1)
	}
	// pow's error over 1.5 ulp per unit of |y log2 x|, and atan2's in ulp.
	pow_ratio :: proc(got, x, y: f32) -> f64 {
		lt := abs(f64(y) * math.log2(abs(f64(x))))
		return (math_ulps(got, math.pow(f64(x), f64(y))) - 1.5) / max(lt, 1)
	}
	worst_pow, worst_atan2: f64
	wp, wa: [2]f32
	for x in grid {
		for j := 0; j + 8 <= len(grid); j += 8 {
			y8 := intrinsics.unaligned_load((^F8)(&grid[j]))
			p, a := transmute([8]f32)fpow8(F8(x), y8), transmute([8]f32)fatan28(F8(x), y8)
			for k in 0 ..< 8 {
				y := grid[j + k]
				if e := pow_ratio(p[k], x, y); e > worst_pow {
					worst_pow, wp = e, {x, y}
				}
				if e := math_ulps(a[k], math.atan2(f64(x), f64(y))); e > worst_atan2 {
					worst_atan2, wa = e, {x, y}
				}
			}
		}
	}
	log.infof("the grid: pow 1.5 + %.4f |y log2 x| ulp at %v; atan2 %.4f ulp at %v", worst_pow, wp, worst_atan2, wa)
	testing.expectf(t, worst_pow <= MATH_GRID[0] + MATH_DRIFT, "pow: the grid's largest 1.5 + %.4f |y log2 x| ulp at %v, was %.4f", worst_pow, wp, MATH_GRID[0])
	testing.expectf(t, worst_atan2 <= MATH_GRID[1] + MATH_DRIFT, "atan2: the grid's largest %.4f ulp at %v, was %.4f", worst_atan2, wa, MATH_GRID[1])
	for c in MATH_POW_PAIRS {
		e := pow_ratio(math_lane(fpow8(F8(c.x), F8(c.y)), 0), c.x, c.y)
		worst_pow = max(worst_pow, e)
		testing.expectf(t, e <= MATH_POW_T, "pow(%v, %v): 1.5 + %.4f |y log2 x| ulp", c.x, c.y, e)
	}
	for c in MATH_ATAN2_PAIRS {
		e := math_ulps(math_lane(fatan28(F8(c.x), F8(c.y)), 0), math.atan2(f64(c.x), f64(c.y)))
		worst_atan2 = max(worst_atan2, e)
		testing.expectf(t, e <= MATH_ATAN2_ULP, "atan(%v, %v): %.4f ulp", c.x, c.y, e)
	}
	log.infof("with the pairs: pow 1.5 + %.4f |y log2 x| ulp; atan2 %.4f ulp", worst_pow, worst_atan2)
}

// Each function's bound in ulp over the range shaders use (sin, cos and tan
// on [-pi, pi], the rest wherever the result is finite): the largest an
// exhaustive sweep of every f32 finds, rounded up. Within Vulkan's bounds:
// 2^-11 absolute for sin and cos on [-pi, pi], 3 + 2|x| ulp for exp and
// exp2, 3 ulp for log and log2 outside [0.5, 2] and 2^-21 absolute inside,
// 4096 ulp for atan (asin, acos, tan and the hyperbolics inherit theirs from
// atan2, sin / cos and exp and log).
@(private = "file")
MATH_ULP := [Math_Fn]f64 {
	.Sin = 1.5, .Cos = 1.6, .Tan = 3.7, .Asin = 2.9, .Acos = 2.5, .Atan = 1.8,
	.Sinh = 2.4, .Cosh = 1.5, .Tanh = 2.7, .Asinh = 2.3, .Acosh = 2.9, .Atanh = 2.6,
	.Exp = 1.1, .Exp2 = 1.1, .Log = 1.3, .Log2 = 2.4,
}
// sin and cos out to 6434, where the Cody-Waite reduction is exact (every
// f32: 2.47 and 2.40).
@(private = "file")
MATH_TRIG_FAR :: 2.5
// About half |x|'s ulp at 10^5.
@(private = "file")
MATH_TRIG_ABS :: 0.004
// pow: the sup over every y of (e - 1.5) / |y log2 x| is ln 2 (1 + K) for
// K the largest relative error of fpow8's log2|x|, in 2^-24: 3.28 over
// every f32 x, so 2.97 (2.94 found, at the first pair). Vulkan's bound,
// inherited from exp2(y * log2(x)), is at least twice that.
@(private = "file")
MATH_POW_T :: 3.0
// atan2: its result depends only on u = fl(min / max), the octant and y's
// sign, so the error's sup is at an end of u's rounding interval: 1.879
// over every u (and found, at the first pair).
@(private = "file")
MATH_ATAN2_ULP :: 1.9
// The sample's largest error for each function, and the grid's for pow and
// atan2, as the kernels make them on every target (MATH_DRIFT more than
// that fails: the references' own last-bit differences are far smaller).
@(private = "file")
MATH_SAMPLE_ULP := [Math_Fn]f64 {
	.Sin = 1.3403, .Cos = 1.4272, .Tan = 2.6910, .Asin = 1.8855, .Acos = 1.9306, .Atan = 1.5017,
	.Sinh = 2.0558, .Cosh = 1.3276, .Tanh = 2.1562, .Asinh = 1.7449, .Acosh = 2.3290, .Atanh = 1.8501,
	.Exp = 0.9928, .Exp2 = 1.0100, .Log = 1.2509, .Log2 = 2.2901,
}
@(private = "file")
MATH_GRID :: [2]f64{0.9444, 1.3333}
@(private = "file")
MATH_DRIFT :: 0.001
// pow's and atan2's worst pairs found (x, y; atan2 as atan(x, y)).
@(private = "file")
MATH_POW_PAIRS := [?]struct {
	x, y: f32,
} {
	{0.70675033, 127.8165}, {0.70481265, -130.76071}, {1.1346468, -351.19315}, {-1.4466956, -62},
	{1.1370442, -393.99432}, {-0.7043096, 89}, {0.7068369, 100}, {0.70621204, 100},
}
@(private = "file")
MATH_ATAN2_PAIRS := [?]struct {
	x, y: f32,
} {
	{1.0299995, 1.9921367}, {2.244307e-39, 4.340746e-39}, {2.8449971e-09, 5.5025495e-09}, {0.5091876, 1.0090053},
	{-0.00014448827, 0.0002757993}, {1.0645635, 1},
}

// Results the functions define exactly, bit for bit: odd functions keep -0,
// exp2 and log2 are exact at powers of two, and the special cases of C99's
// pow and atan2 and of the domains (NaN as any NaN).
@(test)
test_math_edges :: proc(t: ^testing.T) {
	NAN :: u32(0x7fc0_0000)
	INF, NINF, NEG0 :: u32(0x7f80_0000), u32(0xff80_0000), u32(0x8000_0000)
	PIO2_F, PI_F, PIO4_F :: u32(0x3fc9_0fdb), u32(0x4049_0fdb), u32(0x3f49_0fdb)
	same :: proc(got: f32, want: u32) -> bool {
		g := transmute(u32)got
		return g == want || (want == NAN && got != got)
	}
	One :: struct {
		f:       Math_Fn,
		x, want: u32,
	}
	ones := [?]One {
		{.Sin, NEG0, NEG0}, {.Sin, 0, 0}, {.Sin, INF, NAN}, {.Sin, NINF, NAN}, {.Sin, NAN, NAN},
		{.Cos, NEG0, 0x3f80_0000}, {.Cos, INF, NAN}, {.Tan, NEG0, NEG0}, {.Tan, INF, NAN},
		{.Asin, NEG0, NEG0}, {.Asin, 0x3f80_0000, PIO2_F}, {.Asin, 0xbf80_0000, PIO2_F | NEG0}, {.Asin, 0x3f80_0001, NAN},
		{.Acos, 0x3f80_0000, 0}, {.Acos, 0xbf80_0000, PI_F}, {.Acos, 0, PIO2_F}, {.Acos, 0xbf80_0001, NAN},
		{.Atan, NEG0, NEG0}, {.Atan, INF, PIO2_F}, {.Atan, NINF, PIO2_F | NEG0}, {.Atan, 0x3f80_0000, PIO4_F},
		{.Sinh, NEG0, NEG0}, {.Sinh, INF, INF}, {.Sinh, NINF, NINF}, {.Sinh, 0x42b4_0000, INF},
		{.Cosh, NEG0, 0x3f80_0000}, {.Cosh, NINF, INF},
		{.Tanh, NEG0, NEG0}, {.Tanh, INF, 0x3f80_0000}, {.Tanh, NINF, 0xbf80_0000}, {.Tanh, 0x4120_0000, 0x3f80_0000},
		{.Asinh, NEG0, NEG0}, {.Asinh, INF, INF}, {.Asinh, NINF, NINF},
		{.Acosh, 0x3f80_0000, 0}, {.Acosh, 0x3f7f_ffff, NAN}, {.Acosh, INF, INF}, {.Acosh, NINF, NAN},
		{.Atanh, NEG0, NEG0}, {.Atanh, 0x3f80_0000, INF}, {.Atanh, 0xbf80_0000, NINF}, {.Atanh, 0x3f80_0001, NAN},
		{.Exp, 0, 0x3f80_0000}, {.Exp, NEG0, 0x3f80_0000}, {.Exp, INF, INF}, {.Exp, NINF, 0}, {.Exp, 0x42b2_0000, INF}, {.Exp, 0xc2d0_0000, 0},
		{.Exp2, NINF, 0}, {.Exp2, INF, INF}, {.Exp2, 0x4300_0000, INF}, {.Exp2, 0xc316_0000, 0}, {.Exp2, 0xc315_0000, 1},
		{.Log, 0x3f80_0000, 0}, {.Log, 0, NINF}, {.Log, NEG0, NINF}, {.Log, 0xbf80_0000, NAN}, {.Log, INF, INF}, {.Log, NINF, NAN},
		{.Log2, 0, NINF}, {.Log2, NEG0, NINF}, {.Log2, 0xbf80_0000, NAN}, {.Log2, INF, INF}, {.Log2, 1, 0xc315_0000},
	}
	for c in ones {
		got := math_new(c.f, transmute(f32)c.x)
		testing.expectf(t, same(got, c.want), "%v(0x%08x) = 0x%08x, want 0x%08x", c.f, c.x, transmute(u32)got, c.want)
	}
	for k in -149 ..= 127 {
		p := math.ldexp_f32(1, k)
		testing.expectf(t, math_new(.Exp2, f32(k)) == p, "exp2(%d) = %v", k, math_new(.Exp2, f32(k)))
		testing.expectf(t, math_new(.Log2, p) == f32(k), "log2(2^%d) = %v", k, math_new(.Log2, p))
		testing.expectf(t, math_lane(fpow8(2, F8(f32(k))), 3) == p, "pow(2, %d) = %v", k, fpow8(2, F8(f32(k))))
	}
	Two :: struct {
		x, y, want: u32,
	}
	ONE, NONE, TWO, HALF, THREE, NTHREE, NTWO :: u32(0x3f80_0000), u32(0xbf80_0000), u32(0x4000_0000), u32(0x3f00_0000), u32(0x4040_0000), u32(0xc040_0000), u32(0xc000_0000)
	pows := [?]Two {
		{NAN, 0, ONE}, {NAN, NEG0, ONE}, {ONE, NAN, ONE}, {ONE, INF, ONE}, {NONE, INF, ONE}, {NONE, NINF, ONE},
		{NAN, ONE, NAN}, {TWO, NAN, NAN}, {NONE, NAN, NAN},
		{NTWO, HALF, NAN}, {NINF, HALF, INF}, {NINF, NTHREE, NEG0}, {NINF, THREE, NINF}, {NINF, NTWO, 0},
		{NTWO, THREE, 0xc100_0000}, {NTWO, TWO, 0x4080_0000}, {NTWO, NONE, 0xbf00_0000},
		{0, NTHREE, INF}, {NEG0, NTHREE, NINF}, {NEG0, NTWO, INF}, {NEG0, NINF, INF}, {0, NHALF_U32, INF},
		{0, THREE, 0}, {NEG0, THREE, NEG0}, {NEG0, TWO, 0}, {NEG0, HALF, 0}, {0, INF, 0},
		{HALF, INF, 0}, {HALF, NINF, INF}, {TWO, INF, INF}, {TWO, NINF, 0}, {INF, NONE, 0}, {INF, HALF, INF},
		{TWO, 0x4b7f_ffff, INF}, {NTWO, 0x4b7f_ffff, NINF}, {NTWO, 0x4b80_0001, INF}, {0x4120_0000, TWO, 0x42c8_0000},
	}
	for c in pows {
		got := math_lane(fpow8(F8{2, transmute(f32)c.x, 0, -1, 1, 3, -2, 0.5}, F8{0.5, transmute(f32)c.y, -1, 3, 2, 0, 0.5, -7}), 1)
		testing.expectf(t, same(got, c.want), "pow(0x%08x, 0x%08x) = 0x%08x, want 0x%08x", c.x, c.y, transmute(u32)got, c.want)
	}
	atan2s := [?]Two {
		{0, ONE, 0}, {NEG0, ONE, NEG0}, {0, NEG0, PI_F}, {NEG0, NEG0, PI_F | NEG0}, {0, 0, 0}, {NEG0, 0, NEG0},
		{0, NONE, PI_F}, {NEG0, NONE, PI_F | NEG0}, {ONE, 0, PIO2_F}, {ONE, NEG0, PIO2_F}, {NONE, 0, PIO2_F | NEG0},
		{INF, INF, PIO4_F}, {NINF, INF, PIO4_F | NEG0}, {INF, NINF, 0x4016_cbe4}, {NINF, NINF, 0xc016_cbe4},
		{ONE, INF, 0}, {NONE, INF, NEG0}, {ONE, NINF, PI_F}, {NONE, NINF, PI_F | NEG0}, {INF, ONE, PIO2_F}, {NINF, NONE, PIO2_F | NEG0},
		{ONE, ONE, PIO4_F}, {NAN, ONE, NAN}, {0, NAN, NAN}, {NAN, 0, NAN},
	}
	for c in atan2s {
		got := math_lane(fatan28(F8{2, 0, transmute(f32)c.x, -1, 1, 3, -2, 0.5}, F8{0.5, -1, transmute(f32)c.y, 3, 2, 0, 0.5, -7}), 2)
		testing.expectf(t, same(got, c.want), "atan(0x%08x, 0x%08x) = 0x%08x, want 0x%08x", c.x, c.y, transmute(u32)got, c.want)
	}
}

@(private = "file")
NHALF_U32 :: u32(0xbf00_0000)

// Every float built-in the math library computes, in a fragment shader on
// per-pixel operands from a buffer, through the JIT and the interpreter: the
// outputs equal bit for bit, and equal to the library's procs called here
// (NaN canonical), so both engines call them; over the edges, everyday
// operands where glibc's sin, cos, tan, sinh, cosh, exp, exp2, log2 and pow
// round differently (so a path back to libm shows), and 4,096 patterns
// spread over every magnitude, NaNs with payloads and both signs included.
@(test)
test_math_engines :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
push P { readonly float* v; } p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
void main() {
    int idx = int(gl_FragCoord.y) * 64 + int(gl_FragCoord.x);
    float x = p.v[idx * 2];
    float y = p.v[idx * 2 + 1];
    o0 = vec4(sin(x), cos(x), tan(x), asin(x));
    o1 = vec4(acos(x), atan(x), sinh(x), cosh(x));
    o2 = vec4(tanh(x), asinh(x), acosh(x), atanh(x));
    o3 = vec4(exp(x), exp2(x), log(x), log2(x));
    o4 = vec4(pow(x, y), atan(x, y), pow(y, x), atan(y, x));
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	W, H :: 64, 64
	N :: W * H
	inputs := make([]u32, 2 * N, context.temp_allocator)
	s: u32 = 0x9e37_79b9
	next :: proc(s: ^u32) -> u32 {
		s^ ~= s^ << 13
		s^ ~= s^ >> 17
		s^ ~= s^ << 5
		return s^
	}
	for i in 0 ..< 2 * N {
		inputs[i] = next(&s)
	}
	for b, i in MATH_EDGES {
		inputs[4 * i], inputs[4 * i + 2] = b, b | 0x8000_0000
		inputs[4 * i + 1], inputs[4 * i + 3] = MATH_EDGES[(i * 7 + 3) % len(MATH_EDGES)], MATH_EDGES[(i * 5 + 1) % len(MATH_EDGES)] | 0x8000_0000
	}
	LIBM_APART :: [?][2]u32 {
		{0xc2c7_ffbe, 0}, {0xc2c7_fe42, 0}, {0xc2c7_e83e, 0}, {0xc2c7_7cb9, 0}, {0xc2c7_ffe6, 0}, {0xc2c7_ffcc, 0},
		{0xc11f_fe67, 0}, {0xc11f_fd18, 0}, {0xc120_0000, 0}, {0xc11f_fdbf, 0}, {0xc29f_58c3, 0}, {0xc29f_180b, 0},
		{0xc2ef_f4e1, 0}, {0xc2ef_b6b4, 0}, {0x3b44_9b9e, 0}, {0x3b83_1268, 0},
		{0x4001_47ae, 0xc0ff_be77}, {0x4176_3d71, 0xc0ff_be77}, {0x418c_e148, 0xc0ff_be77},
	}
	for v, i in LIBM_APART {
		j := 2 * (2 * len(MATH_EDGES) + i)
		inputs[j], inputs[j + 1] = v[0], v[1]
	}
	inputs[2 * N - 2], inputs[2 * N - 1] = 0xffc0_1234, 0x7f80_0001
	tj, ti := new([5][N][4]f32, context.temp_allocator), new([5][N][4]f32, context.temp_allocator)
	tsj := [5][][4]f32{tj[0][:], tj[1][:], tj[2][:], tj[3][:], tj[4][:]}
	tsi := [5][][4]f32{ti[0][:], ti[1][:], ti[2][:], ti[3][:], ti[4][:]}
	ip, isp := span_of(inputs)
	run_targets(&m.program, mem.ptr_to_bytes(&ip), W, H, tsj[:], temp_scratch(), {spans = {isp}})
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	run_targets(&m.program, mem.ptr_to_bytes(&ip), W, H, tsi[:], temp_scratch(), {spans = {isp}})
	m.program.jit_body, m.program.jit_init = sb, si
	bad := 0
	for p in 0 ..< N {
		x, y := transmute(f32)inputs[2 * p], transmute(f32)inputs[2 * p + 1]
		want: [20]f32
		for f, k in Math_Fn {
			want[k] = math_new(f, x)
		}
		want[16], want[17] = math_lane(fpow8(F8(x), F8(y)), 0), math_lane(fatan28(F8(x), F8(y)), 0)
		want[18], want[19] = math_lane(fpow8(F8(y), F8(x)), 0), math_lane(fatan28(F8(y), F8(x)), 0)
		for k in 0 ..< 20 {
			w := canon_bits(transmute(u32)want[k])
			a, b := transmute(u32)tj[k / 4][p][k % 4], transmute(u32)ti[k / 4][p][k % 4]
			if (a != w || b != w) && bad < 8 {
				testing.expectf(t, false, "x 0x%08x y 0x%08x result %d: jit %08x interp %08x want %08x", inputs[2 * p], inputs[2 * p + 1], k, a, b, w)
				bad += 1
			}
		}
	}
}

// Every NaN a host sees is 0x7fc00000 (an f16 one 0x7e00), in the JIT and
// the interpreter alike, whatever sign and payload the NaN had: a NaN read
// from a buffer (0xffc01234), 0 / 0 (0xffc00000 on x86) and its negation,
// through run_f32, run_targets and run_fragment targets, run_vertex's
// position and varyings, buffer stores (a float, a vec4, a swizzle and a
// struct's float beside its int), r32f, rgba32f and rgba16f image stores,
// floatBitsToInt and floatBitsToUint (into an int varying and a uint
// buffer), and a texture coordinate NaN (textureLod and texture's bias).
// Integers that look like NaNs, infinities, -0 and the largest float are
// left alone.
@(test)
test_nan_canonical :: proc(t: ^testing.T) {
	CANON :: u32(0x7fc0_0000)
	inputs := []u32{0xffc0_1234, 0, 0x7f80_0001, 0x7f80_0000, 0xff80_0000, 0x8000_0000, 0x7f7f_ffff}
	KEEP :: [4]u32{0x7f80_0000, 0xff80_0000, 0x8000_0000, 0x7f7f_ffff}
	in_ptr, in_sp := span_of(inputs)
	interp :: proc(p: ^Program) -> (rawptr, rawptr) {
		sb, si := p.jit_body, p.jit_init
		p.jit_body, p.jit_init = nil, nil
		return sb, si
	}
	all_canon :: proc(t: ^testing.T, what: string, words: []u32, loc := #caller_location) {
		for w, i in words {
			testing.expectf(t, w == CANON, "%s: word %d is %08x", what, i, w, loc = loc)
		}
	}
	frag := `#version 310 es
precision highp float;
push P {
    readonly uint* w;
    texture2D s;
    sampler smp;
} p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
void main() {
    float a = uintBitsToFloat(p.w[0]);
    float z = uintBitsToFloat(p.w[1]);
    float n = z / z;
    o0 = vec4(a, -n, n, -a);
    o2 = vec4(uintBitsToFloat(p.w[3]), uintBitsToFloat(p.w[4]), uintBitsToFloat(p.w[5]), uintBitsToFloat(p.w[6]));
    o1 = vec4(intBitsToFloat(floatBitsToInt(a)), uintBitsToFloat(floatBitsToUint(-n)), uintBitsToFloat(floatBitsToUint(a) ^ 0x7fc00000u), 1.0);
    o1.w = textureLod(p.s, p.smp, vec2(a, -n), n).x + texture(p.s, p.smp, vec2(-a, n), -a).y;
}
`
	fm, ferrs, fok := compile(frag, {profile = .Glsl, stage = .Fragment})
	defer destroy(fm)
	if !testing.expectf(t, fok, "%s", format_errors(ferrs, context.temp_allocator)) {
		return
	}
	Frag_Push :: struct {
		w:   u64,
		s:   u32,
		smp: u32,
	}
	texels := make([][4]f32, 16, context.temp_allocator)
	for &px, i in texels {
		px = {transmute(f32)inputs[0], transmute(f32)inputs[0], f32(i), 1}
	}
	im := channel_image(texels, 4, 4, .Linear)
	fpush := Frag_Push{w = in_ptr, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
	sps := [1]Gpu_Span{in_sp}
	texs := [1]Channel_Image{im}
	for engine in 0 ..< 2 {
		sb, si := fm.program.jit_body, fm.program.jit_init
		if engine == 1 {
			sb, si = interp(&fm.program)
		}
		name := "jit" if engine == 0 else "interp"
		opts := Run_Options{spans = sps[:], textures = texs[:], samplers = OPLAT_SAMPLERS[:]}
		o: [4][4]f32
		run_f32(&fm.program, mem.ptr_to_bytes(&fpush), 2, 2, o[:], temp_scratch(), opts)
		for px in o {
			w := transmute([4]u32)px
			all_canon(t, fmt.tprintf("%s run_f32", name), w[:])
		}
		t0, t1, t2: [4][4]f32
		targets := [3][][4]f32{t0[:], t1[:], t2[:]}
		run_targets(&fm.program, mem.ptr_to_bytes(&fpush), 2, 2, targets[:], temp_scratch(), opts)
		run_fragment(&fm.program, mem.ptr_to_bytes(&fpush), {count = 1, origin = {{0, 0}}}, targets[:], make([]Quad_Lanes, 1, context.temp_allocator), temp_scratch(), opts)
		for px in 0 ..< 4 {
			w0, w1 := transmute([4]u32)t0[px], transmute([4]u32)t1[px]
			testing.expectf(t, transmute([4]u32)t2[px] == KEEP, "%s: o2 %v", name, transmute([4]u32)t2[px])
			all_canon(t, fmt.tprintf("%s o0", name), w0[:])
			all_canon(t, fmt.tprintf("%s o1.xyw", name), {w1[0], w1[1], w1[3]})
			testing.expectf(t, w1[2] == 0, "%s: floatBitsToUint(a) is %08x", name, w1[2] ~ CANON)
		}
		fm.program.jit_body, fm.program.jit_init = sb, si
	}

	vert := `#version 310 es
push P { readonly uint* w; } p;
out vec4 v;
flat out ivec2 iv;
void main() {
    float a = uintBitsToFloat(p.w[0]);
    float z = uintBitsToFloat(p.w[1]);
    float n = z / z;
    gl_Position = vec4(a, -n, n, -a);
    v = vec4(-n, a, uintBitsToFloat(p.w[2]), n);
    iv = ivec2(floatBitsToInt(-a), int(p.w[0]));
}
`
	vm, verrs, vok := compile(vert, {profile = .Glsl, stage = .Vertex})
	defer destroy(vm)
	if !testing.expectf(t, vok, "%s", format_errors(verrs, context.temp_allocator)) {
		return
	}
	vpush := in_ptr
	for engine in 0 ..< 2 {
		sb, si := vm.program.jit_body, vm.program.jit_init
		if engine == 1 {
			sb, si = interp(&vm.program)
		}
		name := "jit" if engine == 0 else "interp"
		pos: [3][4]f32
		vary := make([]f32, 3 * vm.varying_floats, context.temp_allocator)
		run_vertex(&vm.program, mem.ptr_to_bytes(&vpush), 3, pos[:], vary, temp_scratch(), {spans = sps[:]})
		for p in pos {
			w := transmute([4]u32)p
			all_canon(t, fmt.tprintf("%s position", name), w[:])
		}
		for ov in vm.stage_outputs {
			for i in 0 ..< 3 {
				for k in 0 ..< int(ov.type.rows) {
					w := transmute(u32)vary[i * vm.varying_floats + ov.offset + k]
					if ov.name == "iv" && k == 1 {
						testing.expectf(t, w == 0xffc0_1234, "%s: int varying %08x", name, w)
					} else {
						testing.expectf(t, w == CANON, "%s: varying %s.%d is %08x", name, ov.name, k, w)
					}
				}
			}
		}
		vm.program.jit_body, vm.program.jit_init = sb, si
	}

	comp := `#version 310 es
layout(local_size_x = 1) in;
struct S { int i; float f; };
struct R { float f; uint u; vec4 v; vec2 s; S st; };
push P {
    readonly uint* w;
    R* r;
    layout(rgba16f) writeonly image2D i64f;
} p;
void main() {
    float a = uintBitsToFloat(p.w[0]);
    float z = uintBitsToFloat(p.w[1]);
    float n = z / z;
    p.r[0].f = a;
    p.r[0].u = floatBitsToUint(-n);
    p.r[0].v = vec4(n, -n, a, -a);
    p.r[0].s.yx = vec2(-a, n);
    p.r[0].st = S(int(p.w[0]), -n);
    p.r[1].v = vec4(uintBitsToFloat(p.w[3]), uintBitsToFloat(p.w[4]), uintBitsToFloat(p.w[5]), uintBitsToFloat(p.w[6]));
    imageStore(p.i64f, ivec2(0, 0), vec4(a, -a, n, -n));
}
`
	cm, cerrs, cok := compile(comp, {profile = .Glsl, stage = .Compute})
	defer destroy(cm)
	if !testing.expectf(t, cok, "%s", format_errors(cerrs, context.temp_allocator)) {
		return
	}
	Comp_Push :: struct {
		w:    u64,
		r:    u64,
		i64f: u32,
	}
	for engine in 0 ..< 2 {
		sb, si := cm.program.jit_body, cm.program.jit_init
		if engine == 1 {
			sb, si = interp(&cm.program)
		}
		name := "jit" if engine == 0 else "interp"
		out := make([]u32, 24, context.temp_allocator)
		out_ptr, out_sp := span_of(out)
		r64: [4]u16
		imgs := []Storage_Image {
			{data = slice.to_bytes(r64[:]), width = 1, height = 1, format = .Rgba16f},
		}
		csps := [2]Gpu_Span{in_sp, out_sp}
		cpush := Comp_Push{w = in_ptr, r = out_ptr, i64f = 0}
		run_compute(&cm.program, mem.ptr_to_bytes(&cpush), {1, 1, 1}, temp_scratch(), {spans = csps[:], images = imgs})
		// Odin layout: f (0), u (1), v (2..5), s (6..7), st.i (8), st.f (9); r[1].v (12..15)
		all_canon(t, fmt.tprintf("%s buffer", name), {out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[9]})
		testing.expectf(t, out[8] == 0xffc0_1234, "%s: struct int %08x", name, out[8])
		testing.expectf(t, [4]u32{out[12], out[13], out[14], out[15]} == KEEP, "%s: kept floats %v", name, out[12:16])
		testing.expectf(t, r64 == {0x7e00, 0x7e00, 0x7e00, 0x7e00}, "%s: rgba16f %v", name, r64)
		cm.program.jit_body, cm.program.jit_init = sb, si
	}
}

// pow(x, 2.0) is x * x, rounded once: for every lane with y = 2,
// whatever the other lanes of the call hold (the call takes a shortcut only
// when all eight are 2), NaN, infinities and zeros included.
@(test)
test_math_pow_square :: proc(t: ^testing.T) {
	xs := make([dynamic]f32, context.temp_allocator)
	for b: u32 = 0; b <= 0x7f80_0000; b += 1 << 14 {
		append(&xs, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
	}
	for b in MATH_EDGES {
		append(&xs, transmute(f32)b, transmute(f32)(b | 0x8000_0000))
	}
	MIXED :: F8{2, 3, 2, 0.5, 2, 2, -1, 2}
	bad := 0
	for x in xs {
		want := f32(f64(x) * f64(x))
		all2, mixed, all3 := transmute([8]f32)fpow8(F8(x), F8(2)), transmute([8]f32)fpow8(F8(x), MIXED), transmute([8]f32)fpow8(F8(x), F8(3))
		half := transmute([8]f32)fpow8(F8(x), F8(0.5))
		ok := (transmute(u32)all2[0] == transmute(u32)want || (x != x && all2[0] != all2[0])) &&
			transmute(u32)mixed[0] == transmute(u32)all2[0] && transmute(u32)mixed[2] == transmute(u32)all2[0] &&
			(transmute(u32)mixed[1] == transmute(u32)all3[0] || (x != x && mixed[1] != mixed[1])) &&
			(transmute(u32)mixed[3] == transmute(u32)half[0] || (mixed[3] != mixed[3] && half[0] != half[0]))
		if !ok && bad < 8 {
			testing.expectf(t, false, "pow(0x%08x, 2): %v, mixed %v, want %v", transmute(u32)x, all2[0], mixed, want)
			bad += 1
		}
	}
}

// texture()'s level: 0.5 * log2 of the squared length within 2e-6 (f64
// reference), exact at powers of 4, -inf at 0, +inf at +inf, NaN for NaN
// and negative lengths, subnormals included.
@(test)
test_texture_level :: proc(t: ^testing.T) {
	worst, worst_m := 0.0, f32(0)
	for b: u32 = 1; b < 0x7f80_0000; b += 4093 {
		m := transmute(f32)b
		got := transmute([8]f32)quad_level8(F8(m))
		want := 0.5 * math.log2(f64(m))
		// Less the rounding of the level itself to f32 (a 4e-6 step from 32).
		w := abs(f32(want))
		e := abs(f64(got[0]) - want) - 0.5 * f64(transmute(f32)(transmute(u32)w + 1) - w)
		if e > worst {
			worst, worst_m = e, m
		}
	}
	testing.expectf(t, worst <= 2e-6, "level off by %v at %v", worst, worst_m)
	for k in -74 ..= 63 {
		m := math.ldexp_f32(1, 2 * k)
		testing.expectf(t, (transmute([8]f32)quad_level8(F8(m)))[0] == f32(k), "level of 4^%d", k)
	}
	l := transmute([8]f32)quad_level8(F8{0, fval(0x8000_0000), fval(0x7f80_0000), math.nan_f32(), -1, 1, 2, 1e-45})
	testing.expect(t, math.is_inf(l[0], -1) && math.is_inf(l[1], -1) && math.is_inf(l[2], 1) && l[3] != l[3] && l[4] != l[4])
	testing.expect(t, l[5] == 0 && l[6] == 0.5 && abs(f64(l[7]) - 0.5 * math.log2(f64(f32(1e-45)))) <= 2e-6)
}

// A vm_math.odin built-in between many values the JIT keeps in registers
// (its helper call stays inside the basic block, saving and restoring the
// ones still live): the JIT equal to the interpreter bit for bit.
@(test)
test_math_live_across_call :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
push P { readonly float* v; } p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    int q = int(gl_FragCoord.y) * 16 + int(gl_FragCoord.x);
    float x = p.v[q], y = p.v[q + 1];
    float a = x * 1.5, b = y - 2.0, c = x * y, d = x + y, e = x - y, f = y * 3.0, g = x * x, h = y * y, i = a + b, j = c - d;
    float s = sin(x) + cos(y) * exp(b) - atan(c, d) + pow(abs(e), 0.75) + log2(abs(f) + 1.0);
    vec3 w = 0.5 + 0.5 * cos(x + vec3(y, c, d) + vec3(0, 2, 4));
    vec4 z = pow(abs(vec4(e, f, g, h)) + 0.25, vec4(a, b, 1.5, 0.5)) + atan(vec4(i, j, a, b), vec4(c, d, e, f));
    o0 = vec4(a + s * b, c - s * d, e * s + f, g + h * s) + vec4(w, 1.0) * z;
    o1 = vec4(i * j + s, a * b * c, d * e * f, g * h * i * j) - z.wzyx;
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	W, H :: 16, 16
	inputs := make([]u32, W * H + 1, context.temp_allocator)
	s: u32 = 0x1234_5679
	for i in 0 ..< len(inputs) {
		s ~= s << 13; s ~= s >> 17; s ~= s << 5
		inputs[i] = transmute(u32)(f32(i32(s % 2001) - 1000) * 0.013)
	}
	push_ptr, sp := span_of(inputs)
	sps := [1]Gpu_Span{sp}
	tj, ti: [2][W * H][4]f32
	tsj := [2][][4]f32{tj[0][:], tj[1][:]}
	tsi := [2][][4]f32{ti[0][:], ti[1][:]}
	run_targets(&m.program, mem.ptr_to_bytes(&push_ptr), W, H, tsj[:], temp_scratch(), {spans = sps[:]})
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	run_targets(&m.program, mem.ptr_to_bytes(&push_ptr), W, H, tsi[:], temp_scratch(), {spans = sps[:]})
	m.program.jit_body, m.program.jit_init = sb, si
	testing.expect(t, slice.equal(slice.reinterpret([]u32, tj[0][:]), slice.reinterpret([]u32, ti[0][:])))
	testing.expect(t, slice.equal(slice.reinterpret([]u32, tj[1][:]), slice.reinterpret([]u32, ti[1][:])))
}

// A NaN texel of a bound F32 image (texelFetch, Nearest and Linear) leaves
// every target as 0x7fc00000 in both engines, whatever its sign and payload.
@(test)
test_bound_channel_nan_canonical :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
uniform sampler2D s;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    o0 = texelFetch(s, ivec2(gl_FragCoord.xy), 0);
    o1 = texture(s, gl_FragCoord.xy / 4.0);
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	texels: [16][4]f32
	payloads := [4]u32{0xffc0_1234, 0x7f80_0001, 0xff80_0001, 0x7fff_ffff}
	for &px, i in texels {
		for k in 0 ..< 4 {
			px[k] = transmute(f32)payloads[(i + k) % 4]
		}
	}
	for filter in ([2]Channel_Filter{.Nearest, .Linear}) {
		im := channel_image(texels[:], 4, 4, filter)
		texs := [1]Channel_Image{im}
		for engine in 0 ..< 2 {
			t0, t1: [16][4]f32
			outs := [2][][4]f32{t0[:], t1[:]}
			if engine == 0 {
				run_targets_fixed(m, nil, 4, 4, outs[:], texs[:])
			} else {
				run_targets_interp_fixed(m, nil, 4, 4, outs[:], texs[:])
			}
			for o in outs {
				for w in slice.reinterpret([]u32, o) {
					testing.expectf(t, w == 0x7fc0_0000, "%v engine %d: %08x", filter, engine, w)
				}
			}
		}
	}
}

// A signaling NaN gives what the same NaN quieted gives (its quiet bit
// set), in every built-in with a select or a clamp and every vm_math.odin
// built-in, in fragment, vertex and compute, in both engines: the class of v0.0.22's arm64 bug, where LLVM
// turned compare-and-select clamps into fmaxnm and fminnm, which quiet a
// signaling NaN and then return the other operand. Operands come from a
// storage buffer (both signs, several payloads, against ordinary values),
// from uniforms, and from compile-time constants; mac.sh runs this at
// -o:speed on arm64.
// The arm64 JIT's value of a test_signaling_nan_builtins min, max or clamp
// expression (fmaxnm and fminnm, a64_nm; README); ok false for the others,
// which give the interpreter's bits there too.
nan_native_ref :: proc(expr: string, x, y, uz: f32) -> (r: f32, ok: bool) {
	mn :: proc(a, b: f32) -> f32 {return a64_nm(a, b, false)}
	mx :: proc(a, b: f32) -> f32 {return a64_nm(a, b, true)}
	cl :: proc(v, lo, hi: f32) -> f32 {return mn(mx(v, lo), hi)}
	nx := transmute(f32)(transmute(u32)x ~ 0x8000_0000)
	switch expr {
	case "clamp(x, 0.0, 1.0)", "clamp(vec4(x, y, 0.5, -x), 0.0, 1.0).x": return cl(x, 0, 1), true
	case "clamp(0.5, x, 1.0)":                       return cl(0.5, x, 1), true
	case "clamp(0.5, 0.0, x)":                       return cl(0.5, 0, x), true
	case "clamp(x, y, 1.0)":                         return cl(x, y, 1), true
	case "min(x, y)", "min(vec4(x), vec4(y)).z":     return mn(x, y), true
	case "max(x, y)":                                return mx(x, y), true
	case "min(y, x)":                                return mn(y, x), true
	case "max(y, x)", "max(vec3(y), vec3(x)).y":     return mx(y, x), true
	case "min(x, 0.5)":                              return mn(x, 0.5), true
	case "max(x, 0.5)":                              return mx(x, 0.5), true
	case "clamp(vec4(x, y, 0.5, -x), vec4(0.0), vec4(1.0)).w": return cl(nx, 0, 1), true
	case "float(int(clamp(x, -4.0, 4.0)))":          return f32(f_to_i(cl(x, -4, 4))), true
	case "clamp(x, u.x, u.y)":                       return cl(x, 0.25, 0.75), true
	case "min(x, u.z)":                              return mn(x, uz), true
	case "max(u.z, x)":                              return mx(uz, x), true
	case "clamp(u.z, 0.0, 1.0)":                     return cl(uz, 0, 1), true
	case "min(x, uintBitsToFloat(0x7f800001u))":     return mn(x, transmute(f32)u32(0x7f80_0001)), true
	case "min(x, uintBitsToFloat(0x7fc00001u))":     return mn(x, transmute(f32)u32(0x7fc0_0001)), true
	case "clamp(uintBitsToFloat(0xff800123u), 0.0, 1.0)": return cl(transmute(f32)u32(0xff80_0123), 0, 1), true
	case "clamp(uintBitsToFloat(0xffc00123u), 0.0, 1.0)": return cl(transmute(f32)u32(0xffc0_0123), 0, 1), true
	}
	return 0, false
}

@(test)
test_signaling_nan_builtins :: proc(t: ^testing.T) {
	EXPRS := []string{
		"clamp(x, 0.0, 1.0)", "clamp(0.5, x, 1.0)", "clamp(0.5, 0.0, x)", "clamp(x, y, 1.0)",
		"min(x, y)", "max(x, y)", "min(y, x)", "max(y, x)", "min(x, 0.5)", "max(x, 0.5)",
		"step(x, y)", "step(y, x)", "smoothstep(0.0, 1.0, x)", "smoothstep(x, 1.0, 0.5)", "smoothstep(0.0, x, 0.5)", "smoothstep(x, y, 0.5)",
		"mix(x, y, 0.5)", "mix(1.0, 2.0, x)", "mix(x, y, x < y)", "mix(x, 2.0, true)", "mix(0.5, x, false)",
		"sign(x)", "abs(x)", "-x", "floor(x)", "ceil(x)", "fract(x)", "trunc(x)", "round(x)", "roundEven(x)",
		"mod(x, y)", "mod(y, x)", "x < y ? x : y", "x > y ? x : y", "x >= 0.5 ? 1.0 : x", "isnan(x) ? 1.0 : 0.0", "isinf(x) ? 1.0 : 0.0",
		"sqrt(x)", "inversesqrt(x)", "x * 1.0", "x + 0.0", "length(vec2(x, y))", "dot(vec2(x, 1.0), vec2(y, 2.0))",
		"faceforward(vec2(x, 1.0), vec2(y, 1.0), vec2(1.0)).x", "faceforward(vec2(1.0), vec2(1.0), vec2(x, y)).y",
		"clamp(vec4(x, y, 0.5, -x), 0.0, 1.0).x", "clamp(vec4(x, y, 0.5, -x), vec4(0.0), vec4(1.0)).w",
		"min(vec4(x), vec4(y)).z", "max(vec3(y), vec3(x)).y", "step(vec2(x), vec2(0.5)).x", "smoothstep(vec2(0.0), vec2(1.0), vec2(x)).y",
		"float(int(clamp(x, -4.0, 4.0)))", "float(x == x)", "float(x != y)", "float(floatBitsToUint(x) >> 31u)",
		"clamp(x, u.x, u.y)", "min(x, u.z)", "max(u.z, x)", "smoothstep(u.x, u.y, x)", "clamp(u.z, 0.0, 1.0)", "step(u.z, x)",
		"sin(x)", "cos(x)", "tan(x)", "asin(x)", "acos(x)", "atan(x)", "atan(x, y)", "atan(y, x)", "atan(x, 1.0)", "atan(1.0, x)",
		"sinh(x)", "cosh(x)", "tanh(x)", "asinh(x)", "acosh(x)", "atanh(x)", "exp(x)", "exp2(x)", "log(x)", "log2(x)",
		"pow(x, y)", "pow(y, x)", "pow(x, 2.0)", "pow(1.0, x)", "pow(x, 0.0)", "pow(x, u.z)",
		"min(x, uintBitsToFloat(0x7f800001u))", "min(x, uintBitsToFloat(0x7fc00001u))",
		"clamp(uintBitsToFloat(0xff800123u), 0.0, 1.0)", "clamp(uintBitsToFloat(0xffc00123u), 0.0, 1.0)",
	}
	N := len(EXPRS)
	// Compute writes every result to a buffer; fragment and vertex shaders
	// take 16 at a time, as four vec4 targets or varyings.
	CHUNK :: 16
	shader :: proc(stage: Stage, exprs: []string, first, count: int) -> string {
		b := strings.builder_make(context.temp_allocator)
		fmt.sbprintf(&b, "#version 310 es\nprecision highp float;\n")
		if stage == .Compute {
			fmt.sbprintf(&b, "layout(local_size_x = 8) in;\npush P {{\n    readonly uint* w;\n    float* r;\n    vec4 u;\n}} inp;\n")
		} else {
			for i in 0 ..< 4 {
				if stage == .Fragment {
					fmt.sbprintf(&b, "layout(location = %d) out vec4 v%d;\n", i, i)
				} else {
					fmt.sbprintf(&b, "out vec4 v%d;\n", i)
				}
			}
			fmt.sbprintf(&b, "push P {{\n    readonly uint* w;\n    vec4 u;\n}} inp;\n")
		}
		fmt.sbprintf(&b, "void main() {{\n")
		p := "gl_GlobalInvocationID.x" if stage == .Compute else ("uint(gl_VertexID)" if stage == .Vertex else "uint(gl_FragCoord.y) * 8u + uint(gl_FragCoord.x)")
		fmt.sbprintf(&b, "    uint p = %s;\n    float x = uintBitsToFloat(inp.w[2u * p]);\n    float y = uintBitsToFloat(inp.w[2u * p + 1u]);\n    vec4 u = inp.u;\n    float r[%d];\n", p, CHUNK if stage != .Compute else count)
		for k in 0 ..< count {
			fmt.sbprintf(&b, "    r[%d] = %s;\n", k, exprs[first + k])
		}
		if stage == .Compute {
			fmt.sbprintf(&b, "    for (int k = 0; k < %d; k++) {{ inp.r[int(p) * %d + k] = r[k]; }}\n", count, count)
		} else {
			for k in count ..< CHUNK {fmt.sbprintf(&b, "    r[%d] = 0.0;\n", k)}
			for i in 0 ..< 4 {fmt.sbprintf(&b, "    v%d = vec4(r[%d], r[%d], r[%d], r[%d]);\n", i, 4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3)}
			if stage == .Vertex {fmt.sbprintf(&b, "    gl_Position = vec4(0.0);\n")}
		}
		fmt.sbprintf(&b, "}}\n")
		return strings.to_string(b)
	}
	stages := [3]Stage{.Fragment, .Vertex, .Compute}
	// Pairs: each NaN against itself, the other NaNs and ordinary values.
	snans := []u32{0x7f80_0001, 0xff80_0001, 0x7fa0_0000, 0xffbf_ffff, 0x7f80_1234, 0xffc0_1234, 0x7fc0_0000}
	plain := []u32{0, 0x8000_0000, transmute(u32)f32(0.5), transmute(u32)f32(-2), transmute(u32)f32(3), 0x7f80_0000, 0xff80_0000, transmute(u32)f32(1e-40)}
	words_s := make([dynamic]u32, context.temp_allocator)
	for a in snans {
		for b in snans {append(&words_s, a, b)}
		for b in plain {append(&words_s, a, b, b, a)}
	}
	for len(words_s) % 16 != 0 {append(&words_s, 0)}
	P := len(words_s) / 2
	words_q := make([]u32, len(words_s), context.temp_allocator)
	for w, i in words_s {
		words_q[i] = w | 0x0040_0000 if w & 0x7fff_ffff > 0x7f80_0000 else w
	}
	// Uniforms (0.25, 0.75, NaN): the NaN signaling, then quiet.
	for stage in stages {
		results: [2][2][]u32 // [quiet][engine], [pair][expression]
		for &r in results {
			for &e in r {e = make([]u32, P * N, context.temp_allocator)}
		}
		step := N if stage == .Compute else CHUNK
		for first := 0; first < N; first += step {
			count := min(step, N - first)
			m, errs, ok := compile(shader(stage, EXPRS, first, count), {profile = .Glsl, stage = stage})
			defer destroy(m)
			if !testing.expectf(t, ok, "%v: %s", stage, format_errors(errs, context.temp_allocator)) {
				return
			}
			when JIT_ENABLED {
				testing.expectf(t, (m.program.jit_body != nil) == jit_ready, "%v expressions %d..: jit compiled %v", stage, first, m.program.jit_body != nil)
			}
			for quiet in 0 ..< 2 {
				uv := [4]f32{0.25, 0.75, transmute(f32)u32(0x7fc0_0001 if quiet == 1 else 0x7f80_0001), 1}
				in_w := words_q if quiet == 1 else words_s[:]
				wp, wsp := span_of(in_w)
				for engine in 0 ..< 2 {
					out := make([]u32, P * count, context.temp_allocator)
					op, osp := span_of(out)
					push_bytes := alloc_block(m.push.size)
					set_push_raw(m, push_bytes, "w", wp)
					set_push_raw(m, push_bytes, "u", uv)
					spans: []Gpu_Span = {wsp}
					if stage == .Compute {
						set_push_raw(m, push_bytes, "r", op)
						sp2 := [2]Gpu_Span{wsp, osp}
						spans = slice.clone(sp2[:], context.temp_allocator)
					}
					opts := Run_Options{spans = spans}
					sb, si := m.program.jit_body, m.program.jit_init
					if engine == 1 {
						m.program.jit_body, m.program.jit_init = nil, nil
					}
					dst := results[quiet][engine]
					switch stage {
					case .Fragment:
						tg: [4][][4]f32
						for &x in tg {x = make([][4]f32, P, context.temp_allocator)}
						run_targets(&m.program, push_bytes, 8, P / 8, tg[:], temp_scratch(), opts)
						for p in 0 ..< P {
							for k in 0 ..< count {dst[p * N + first + k] = transmute(u32)tg[k / 4][p][k % 4]}
						}
					case .Vertex:
						pos := make([][4]f32, P, context.temp_allocator)
						vary := make([]f32, P * m.varying_floats, context.temp_allocator)
						run_vertex(&m.program, push_bytes, P, pos, vary, temp_scratch(), opts)
						for ov in m.stage_outputs {
							vi := int(ov.name[1] - '0')
							for p in 0 ..< P {
								for c in 0 ..< 4 {
									if k := vi * 4 + c; k < count {dst[p * N + first + k] = transmute(u32)vary[p * m.varying_floats + ov.offset + c]}
								}
							}
						}
					case .Compute:
						run_compute(&m.program, push_bytes, {P / 8, 1, 1}, temp_scratch(), opts)
						copy(dst, out)
					}
					m.program.jit_body, m.program.jit_init = sb, si
				}
			}
		}
		ref := results[1][1]
		bad := 0
		for quiet in 0 ..< 2 {
			for engine in 0 ..< 2 {
				for w, i in results[quiet][engine] {
					want := ref[i]
					when JIT_A64 {
						// The arm64 JIT's min, max and clamp: a64_nm's.
						if engine == 0 {
							ws := words_q if quiet == 1 else words_s[:]
							uz := transmute(f32)u32(0x7fc0_0001 if quiet == 1 else 0x7f80_0001)
							if r, native := nan_native_ref(EXPRS[i % N], transmute(f32)ws[2 * (i / N)], transmute(f32)ws[2 * (i / N) + 1], uz); native {
								want = 0x7fc0_0000 if r != r else transmute(u32)r
							}
						}
					}
					if w != want && bad < 8 {
						testing.expectf(t, false, "%v %s, %s: pair %08x %08x: %s = %08x, want %08x (quiet interpreter %08x)", stage, "signaling" if quiet == 0 else "quiet", "jit" if engine == 0 else "interp", words_s[2 * (i / N)], words_s[2 * (i / N) + 1], EXPRS[i % N], w, want, ref[i])
						bad += 1
					}
				}
			}
		}
		// Constant operands: a signaling NaN as its quiet twin.
		for p in 0 ..< P {
			for k := N - 4; k < N; k += 2 {
				a, b := results[0][1][p * N + k], results[0][1][p * N + k + 1]
				if a != b && bad < 8 {
					testing.expectf(t, false, "%v: %s = %08x but %s = %08x", stage, EXPRS[k], a, EXPRS[k + 1], b)
					bad += 1
				}
			}
		}
	}
}

// NEON's min and max (fminnm, fmaxnm) as the arm64 JIT takes them: a
// signaling NaN operand gives NaN, a quiet one the other operand, and -0.0 is
// below +0.0.
a64_nm :: proc(a, b: f32, is_max: bool) -> f32 {
	ab, bb := transmute(u32)a, transmute(u32)b
	snan :: proc(w: u32) -> bool {return w & 0x7fff_ffff > 0x7f80_0000 && w & 0x40_0000 == 0}
	if snan(ab) || snan(bb) {
		return transmute(f32)u32(0x7fc0_0000)
	}
	if a != a {return b}
	if b != b {return a}
	if a == b {
		// Zeros of either sign: max takes +0.0, min -0.0.
		return transmute(f32)(ab & bb if is_max else ab | bb)
	}
	return max(a, b) if is_max else min(a, b)
}

// The arm64 hazards against the interpreter over NaNs (quiet and
// signaling, both signs), infinities, signed zeros, subnormals, values at
// and past the int and uint range, and ordinary ones, every pair, in a
// fragment and a compute shader: the conversions, rounding, selects,
// compares, division and the other float operations bit for bit (NEON and
// the interpreter agree there), and min, max, clamp and smoothstep's clamp,
// which the arm64 JIT takes from NEON (README), as a64_nm gives them there
// (on x86 bit for bit with the interpreter too). The outputs are
// canonical, so every NaN is 0x7fc00000.
@(test)
test_jit_native_edges :: proc(t: ^testing.T) {
	EXACT := []string{
		"float(int(x))", "float(uint(x))", "floor(x)", "ceil(x)", "trunc(x)", "round(x)", "roundEven(x)", "fract(x)",
		"x / y", "mod(x, y)", "sqrt(x)", "inversesqrt(x)", "sign(x)", "x < y ? x : y", "step(x, y)", "float(isnan(x)) + 2.0 * float(isinf(y))",
		"mix(x, y, 0.25)", "abs(x) - x", "float(floatBitsToUint(x) >> 16u)", "uintBitsToFloat(floatBitsToUint(y))",
		"float(x == y) + 2.0 * float(x != y) + 4.0 * float(x <= y) + 8.0 * float(x > y)", "float(int(x) / int(y)) + float(int(x) % int(y))",
		"float(uint(x) / uint(y)) + float(uint(x) % uint(y))", "float(int(x) >> (int(y) & 31)) + float(uint(x) << (uint(y) & 31u))",
		"float(-int(x)) + float(abs(int(y)))", "float(x > 0.0 && y < 0.0) + 2.0 * float(x != 0.0 || y != 0.0)", "x * y + y", "x - y * 0.5",
		"float(sign(int(x)))", "float(min(int(x), int(y))) + float(max(uint(x), uint(y)))", "float(clamp(int(x), -3, int(y)))", "float(uint(int(x)))",
	}
	NATIVE := []string{
		"min(x, y)", "max(x, y)", "min(x, 0.5)", "max(-0.0, x)", "clamp(x, 0.0, 1.0)", "clamp(x, y, 2.0)", "clamp(0.5, x, y)", "smoothstep(x, y, 0.5)",
		"smoothstep(0.0, 1.0, x)", "float(int(clamp(x, -4.0, 4.0)))", "min(y, x)", "max(y, x)", "clamp(y, -0.0, 0.0)", "clamp(x, 0.0, y)", "smoothstep(-1.0, 1.5, x)", "max(x, 0.0) + min(y, 1.0)",
	}
	_ :: native_ref
	native_ref :: proc(k: int, x, y: f32) -> f32 {
		mn :: proc(a, b: f32) -> f32 {return a64_nm(a, b, false)}
		mx :: proc(a, b: f32) -> f32 {return a64_nm(a, b, true)}
		ss :: proc(e0, e1, v: f32) -> f32 {
			// The subtract and divide quiet a NaN (which LLVM may fold
			// away here: (v - 0.0) / 1.0 is v).
			t := (v - e0) / (e1 - e0)
			if t != t {
				t = transmute(f32)(transmute(u32)t | 0x40_0000)
			}
			s := mn(mx(t, 0), 1)
			return s * s * (3 - 2 * s)
		}
		switch k {
		case 0:  return mn(x, y)
		case 1:  return mx(x, y)
		case 2:  return mn(x, 0.5)
		case 3:  return mx(transmute(f32)u32(0x8000_0000), x)
		case 4:  return mn(mx(x, 0), 1)
		case 5:  return mn(mx(x, y), 2)
		case 6:  return mn(mx(0.5, x), y)
		case 7:  return ss(x, y, 0.5)
		case 8:  return ss(0, 1, x)
		case 9:  return f32(f_to_i(mn(mx(x, -4), 4)))
		case 10: return mn(y, x)
		case 11: return mx(y, x)
		case 12: return mn(mx(y, transmute(f32)u32(0x8000_0000)), 0)
		case 13: return mn(mx(x, 0), y)
		case 14: return ss(-1, 1.5, x)
		case:    return mx(x, 0) + mn(y, 1)
		}
	}
	edges := []u32{
		0, 0x8000_0000, 0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0xffa0_1234, 0x7f80_0000, 0xff80_0000,
		1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x7f7f_ffff, 0xff7f_ffff,
		transmute(u32)f32(0.5), transmute(u32)f32(-0.5), transmute(u32)f32(1), transmute(u32)f32(-1), transmute(u32)f32(2.5), transmute(u32)f32(-3.5),
		transmute(u32)f32(2147483648), transmute(u32)f32(-2147483648), transmute(u32)f32(2147483520), transmute(u32)f32(-2147483904),
		transmute(u32)f32(4294967296), transmute(u32)f32(4294967040), transmute(u32)f32(1e10), transmute(u32)f32(-1e10),
		transmute(u32)f32(7), transmute(u32)f32(-7), transmute(u32)f32(0.3), transmute(u32)f32(1e-30),
	}
	E := len(edges)
	P := E * E
	words := make([]u32, 2 * P, context.temp_allocator)
	for i in 0 ..< E {
		for j in 0 ..< E {
			words[2 * (i * E + j)] = edges[i]
			words[2 * (i * E + j) + 1] = edges[j]
		}
	}
	shader :: proc(compute: bool, exprs: []string) -> string {
		b := strings.builder_make(context.temp_allocator)
		fmt.sbprintf(&b, "#version 310 es\nprecision highp float;\n")
		if compute {
			fmt.sbprintf(&b, "layout(local_size_x = 8) in;\npush P {{\n    readonly uint* w;\n    float* r;\n}} inp;\n")
		} else {
			for i in 0 ..< 4 {fmt.sbprintf(&b, "layout(location = %d) out vec4 v%d;\n", i, i)}
			fmt.sbprintf(&b, "push P {{ readonly uint* w; }} inp;\n")
		}
		fmt.sbprintf(&b, "void main() {{\n")
		fmt.sbprintf(&b, "    uint p = %s;\n", "gl_GlobalInvocationID.x" if compute else "uint(gl_FragCoord.y) * 32u + uint(gl_FragCoord.x)")
		fmt.sbprintf(&b, "    float x = uintBitsToFloat(inp.w[2u * p]);\n    float y = uintBitsToFloat(inp.w[2u * p + 1u]);\n    float r[16];\n")
		for e, k in exprs {fmt.sbprintf(&b, "    r[%d] = %s;\n", k, e)}
		if compute {
			fmt.sbprintf(&b, "    for (int k = 0; k < 16; k++) {{ inp.r[int(p) * 16 + k] = r[k]; }}\n")
		} else {
			for i in 0 ..< 4 {fmt.sbprintf(&b, "    v%d = vec4(r[%d], r[%d], r[%d], r[%d]);\n", i, 4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3)}
		}
		fmt.sbprintf(&b, "}}\n")
		return strings.to_string(b)
	}
	groups := [3][]string{EXACT[:16], EXACT[16:], NATIVE}
	wp, wsp := span_of(words)
	for compute in ([2]bool{false, true}) {
		for exprs, gi in groups {
			src := shader(compute, exprs)
			m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute if compute else .Fragment})
			defer destroy(m)
			if !testing.expectf(t, ok, "%s\n%s", format_errors(errs, context.temp_allocator), src) {
				continue
			}
			when JIT_ENABLED {
				testing.expectf(t, (m.program.jit_body != nil) == jit_ready, "group %d compute=%v: jit compiled %v", gi, compute, m.program.jit_body != nil)
			}
			res: [2][]u32 // [engine]: [pair * 16 + expression]
			for engine in 0 ..< 2 {
				out := make([]u32, P * 16, context.temp_allocator)
				sb, si := m.program.jit_body, m.program.jit_init
				if engine == 1 {
					m.program.jit_body, m.program.jit_init = nil, nil
				}
				if compute {
					op, osp := span_of(out)
					cpush := [2]u64{wp, op}
					run_compute(&m.program, slice.to_bytes(cpush[:]), {P / 8, 1, 1}, temp_scratch(), {spans = {wsp, osp}})
				} else {
					tg: [4][][4]f32
					for &x in tg {x = make([][4]f32, P, context.temp_allocator)}
					run_targets(&m.program, mem.ptr_to_bytes(&wp), 32, P / 32, tg[:], temp_scratch(), {spans = {wsp}})
					for p in 0 ..< P {
						for k in 0 ..< 16 {out[p * 16 + k] = transmute(u32)tg[k / 4][p][k % 4]}
					}
				}
				m.program.jit_body, m.program.jit_init = sb, si
				res[engine] = out
			}
			bad := 0
			for p in 0 ..< P {
				for k in 0 ..< 16 {
					want := res[1][p * 16 + k]
					when JIT_A64 {
						if gi == 2 && m.program.jit_body != nil {
							r := native_ref(k, transmute(f32)words[2 * p], transmute(f32)words[2 * p + 1])
							want = 0x7fc0_0000 if r != r else transmute(u32)r
						}
					}
					if got := res[0][p * 16 + k]; got != want && bad < 8 {
						testing.expectf(t, false, "group %d compute=%v (x, y) = (%08x, %08x): %s = %08x, want %08x (interpreter %08x)", gi, compute, words[2 * p], words[2 * p + 1], exprs[k], got, want, res[1][p * 16 + k])
						bad += 1
					}
				}
			}
		}
	}
}

@(test)
test_jit_implicit_min_max :: proc(t: ^testing.T) {
	W, H :: 4, 2
	base := make([][4]f32, 16 * 16, context.temp_allocator)
	for &p in base {
		p = {0, 0, 0, 1}
	}
	l1 := make([][4]f32, 8 * 8, context.temp_allocator)
	for &p in l1 {
		p = {1, 0, 0, 1}
	}
	l2 := make([][4]f32, 4 * 4, context.temp_allocator)
	for &p in l2 {
		p = {2, 0, 0, 1}
	}
	l3 := make([][4]f32, 2 * 2, context.temp_allocator)
	for &p in l3 {
		p = {3, 0, 0, 1}
	}
	l4 := [1][4]f32{{4, 0, 0, 1}}
	lvls := [4]Channel_Level{channel_level(l1, 8, 8), channel_level(l2, 4, 4), channel_level(l3, 2, 2), channel_level(l4[:], 1, 1)}
	im := channel_image(base, 16, 16, .Nearest)
	im.levels = lvls[:]

	grad := `#version 310 es
precision highp float;
uniform sampler2D s;
uniform float uZero;
out vec4 o;
void main() {
    float nan_v = uZero / uZero;
    o = textureGrad(s, gl_FragCoord.xy / 8.0, vec2(DX, 0.0), vec2(0.25, 0.0));
}
`
	run_grad :: proc(t: ^testing.T, src: string, engine: int, tex: Channel_Image) -> [][4]f32 {
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
			return nil
		}
		when JIT_ENABLED {
			testing.expect_value(t, m.program.jit_body != nil, jit_ready)
		}
		block := alloc_block(max(m.block_size, 64))
		set_uniform(m, block, "uZero", {0.0})
		o := make([][4]f32, W * H, context.temp_allocator)
		texs := [1]Channel_Image{tex}
		if engine == 0 {
			run_f32_fixed(m, block, W, H, o, texs[:])
		} else {
			run_f32_interp_fixed(m, block, W, H, o, texs[:])
		}
		return o
	}
	g_nan, _ := strings.replace_all(grad, "DX", "nan_v", context.temp_allocator)
	g_zero, _ := strings.replace_all(grad, "DX", "0.0", context.temp_allocator)
	got := run_grad(t, g_nan, 0, im)
	// fmaxnm(NaN, |dy|^2) is |dy|^2: the lod of a zero dx.
	want := run_grad(t, g_zero if JIT_A64 else g_nan, 1, im)
	if testing.expect_value(t, len(got), len(want)) {
		for k in 0 ..< len(got) {
			testing.expectf(t, transmute([4]u32)got[k] == transmute([4]u32)want[k], "textureGrad pixel %d: jit %v, want %v", k, got[k], want[k])
		}
	}

	// The Shadertoy wrapper's clamp and SkSL's saturate of -0.0, a signaling
	// NaN, a quiet one and 0.5.
	srcs := [2]string{`
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = vec4(-0.0, uintBitsToFloat(0x7f800001u + uint(fragCoord.x) * 0u), uintBitsToFloat(0x7fc00000u + uint(fragCoord.y) * 0u), 1.0);
}
`, `
uniform float uZero;
half4 main(float2 p) {
    return half4(saturate(-uZero), saturate(uZero / uZero), saturate(p.x * 0.0 + 0.5), 1.0);
}
`}
	profiles := [2]Profile{.Shadertoy, .Sksl}
	for src, si in srcs {
		m, errs, ok := compile(src, {profile = profiles[si], stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
			continue
		}
		block := alloc_block(max(m.block_size, 64))
		set_uniform(m, block, "uZero", {0.0})
		oj := make([][4]f32, W * H, context.temp_allocator)
		oi := make([][4]f32, W * H, context.temp_allocator)
		run_f32_fixed(m, block, W, H, oj, nil)
		run_f32_interp_fixed(m, block, W, H, oi, nil)
		want := transmute([4]u32)oi[0]
		when JIT_A64 {
			if m.program.jit_body != nil {
				cl :: proc(v: u32) -> u32 {
					r := a64_nm(a64_nm(transmute(f32)v, 0, true), 1, false)
					return 0x7fc0_0000 if r != r else transmute(u32)r
				}
				// The interpreter's clamp gives -0.0, 0 and 0 for the
				// first two and a quiet NaN; fmaxnm and fminnm +0.0, 1.0
				// for the signaling NaN, 0 for the quiet one.
				if si == 0 {
					want = {cl(0x8000_0000), cl(0x7f80_0001), cl(0x7fc0_0000), want[3]}
				} else {
					want = {cl(0x8000_0000), cl(0x7fc0_0000), want[2], want[3]}
				}
			}
		}
		for px in 0 ..< W * H {
			testing.expectf(t, transmute([4]u32)oj[px] == want, "%v pixel %d: jit %8x, want %8x (interpreter %8x)", profiles[si], px, transmute([4]u32)oj[px], want, transmute([4]u32)oi[px])
		}
	}
}

// Dynamic indexing and buffer reads whose index is the same within each
// quad but not across the two of a batch: the JIT's every-lane-alike fast
// paths (Load_Dyn, Load_Buf) must see both halves. Shift counts outside
// [0, 31], negative ones included, masked to 31 as the interpreter does.
// Both against the interpreter, bit for bit.
@(test)
test_jit_quad_uniform_and_shifts :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
push P {
    readonly uint* w;
    float uK;
} p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    int q = int(gl_FragCoord.x) / 2;
    float arr[8];
    for (int i = 0; i < 8; i++) { arr[i] = float(i * i) + p.uK; }
    vec4 v4[4];
    for (int i = 0; i < 4; i++) { v4[i] = vec4(float(i), float(i) * 2.0, p.uK, -float(i)); }
    o0 = vec4(arr[q], float(p.w[q]), float(p.w[q * 3 + 1]), v4[q & 3].y);
    // Counts from the buffer: 0, 1, 31, 32, 33, 63, 64, 255, -1, -31, -32, -33, min and max int.
    uint a = p.w[16 + (int(gl_FragCoord.y) & 3)];
    int c = int(p.w[20 + int(gl_FragCoord.x) % 14]);
    o1 = vec4(uintBitsToFloat(a << uint(c)), uintBitsToFloat(a >> uint(c)), intBitsToFloat(int(a) >> c), intBitsToFloat(int(a) << c));
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	when JIT_ENABLED {
		testing.expect_value(t, m.program.jit_body != nil, jit_ready)
	}
	words := make([]u32, 64, context.temp_allocator)
	for &w, i in words {
		w = u32(i * 7 + 3)
	}
	words[16], words[17], words[18], words[19] = 0x8000_0001, 0xffff_ffff, 1, 0x1234_5678
	counts := []i32{0, 1, 31, 32, 33, 63, 64, 255, -1, -31, -32, -33, min(i32), max(i32)}
	for c, i in counts {
		words[20 + i] = u32(c)
	}
	ptr, sp := span_of(words)
	sps := [1]Gpu_Span{sp}
	P_Push :: struct {
		w:  u64,
		uk: f32,
	}
	push := P_Push{w = ptr, uk = 0.5}
	W, H :: 28, 4
	tj := [2][][4]f32{make([][4]f32, W * H, context.temp_allocator), make([][4]f32, W * H, context.temp_allocator)}
	ti := [2][][4]f32{make([][4]f32, W * H, context.temp_allocator), make([][4]f32, W * H, context.temp_allocator)}
	run_targets(&m.program, mem.ptr_to_bytes(&push), W, H, tj[:], temp_scratch(), {spans = sps[:]})
	sb, si := m.program.jit_body, m.program.jit_init
	m.program.jit_body, m.program.jit_init = nil, nil
	run_targets(&m.program, mem.ptr_to_bytes(&push), W, H, ti[:], temp_scratch(), {spans = sps[:]})
	m.program.jit_body, m.program.jit_init = sb, si
	bad := 0
	for k in 0 ..< 2 {
		for p in 0 ..< W * H {
			if transmute([4]u32)tj[k][p] != transmute([4]u32)ti[k][p] && bad < 8 {
				testing.expectf(t, false, "target %d pixel %d: jit %8x interp %8x", k, p, transmute([4]u32)tj[k][p], transmute([4]u32)ti[k][p])
				bad += 1
			}
		}
	}
}

// An rgba8 imageStore of a signaling NaN stores 0, as of a quiet one: the
// stored value is canonical before image_store_fmt clamps it, so the
// compare-and-select clamp LLVM makes fmaxnm and fminnm on arm64 never sees
// a signaling NaN.
@(test)
test_signaling_nan_rgba8_store :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 4) in;
push P {
    readonly uint* w;
    layout(rgba8) writeonly image2D o8;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec4 v = vec4(uintBitsToFloat(p.w[i]), -uintBitsToFloat(p.w[i]), min(uintBitsToFloat(p.w[i]), 2.0), 0.5);
    imageStore(p.o8, ivec2(int(i), 0), v);
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	words := []u32{0x7f80_0001, 0xff80_0001, 0x7fa0_1234, 0x7fc0_0000}
	ptr, sp := span_of(words)
	sps := [1]Gpu_Span{sp}
	P_Push :: struct {
		w:  u64,
		o8: u32,
	}
	push := P_Push{w = ptr, o8 = 0}
	for engine in 0 ..< 2 {
		px: [4][4]u8
		imgs := []Storage_Image{{data = slice.to_bytes(px[:]), width = 4, height = 1, format = .Rgba8}}
		sb, si := m.program.jit_body, m.program.jit_init
		if engine == 1 {
			m.program.jit_body, m.program.jit_init = nil, nil
		}
		run_compute(&m.program, mem.ptr_to_bytes(&push), {1, 1, 1}, temp_scratch(), {spans = sps[:], images = imgs})
		m.program.jit_body, m.program.jit_init = sb, si
		for p, i in px {
			want := [4]u8{0, 0, 0, 128}
			when JIT_A64 {
				// min(NaN, 2.0) is fminnm's 2.0 in the arm64 JIT for a
				// quiet NaN (a signaling one gives NaN; README).
				if engine == 0 && sb != nil && words[i] & 0x40_0000 != 0 {
					want[2] = 255
				}
			}
			testing.expectf(t, p == want, "engine %d, %08x: %v", engine, words[i], p)
		}
	}
}

// round() and the rgba8 store's rounding, both half away from zero, at
// every place where it decides: each half-integer tie up to 4096 and the
// floats 3 ulps either side, the ties and integers around 2^22, 2^23 and
// 2^24 where f32's spacing reaches 0.5, 1 and 2, every 65,537th pattern of
// all 2^32 (NaNs, infinities and subnormals among them), and for the store
// v = (k + 0.5) / 255 and 3 ulps either side for every k; both engines,
// bit for bit, against math.round (a NaN reads back canonical).
@(test)
test_round_half_away :: proc(t: ^testing.T) {
	src := `#version 310 es
layout(local_size_x = 64) in;
push P {
    readonly uint* w;
    writeonly uint* o;
    layout(rgba8) writeonly image2D o8;
    uint uWidth;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    float x = uintBitsToFloat(p.w[i]);
    p.o[i] = floatBitsToUint(round(x));
    imageStore(p.o8, ivec2(int(i % p.uWidth), int(i / p.uWidth)), vec4(x, x * 0.25, -x, 1.0));
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Compute})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	xs := make([dynamic]f32, context.temp_allocator)
	around :: proc(xs: ^[dynamic]f32, c: f32, r: int) {
		b := transmute(i32)c
		for d in -r ..= r {
			append(xs, transmute(f32)(b + i32(d)))
			append(xs, -transmute(f32)(b + i32(d)))
		}
	}
	for k in 0 ..< 8192 {
		around(&xs, f32(k) * 0.5, 3)
	}
	for e in ([?]f32{4194304, 8388608, 16777216}) {
		for k in -8 ..= 8 {
			around(&xs, e + f32(k) * 0.5, 3)
		}
	}
	for b: u64 = 0; b < 1 << 32; b += 65537 {
		append(&xs, transmute(f32)u32(b))
	}
	for k in 0 ..< 255 {
		around(&xs, (f32(k) + 0.5) / 255, 3)
	}
	for len(xs) % 64 != 0 {
		append(&xs, 0.5)
	}
	n := len(xs)
	W :: 1024
	words := slice.reinterpret([]u32, xs[:])
	ref_round :: proc(x: f32) -> u32 {
		return 0x7fc0_0000 if x != x else transmute(u32)f32(math.round(f64(x)))
	}
	ref_unorm :: proc(v: f32) -> u8 {
		c := min(max(v, 0), 1) if v == v else 0
		return u8(math.round(f64(c * 255)))
	}
	in_ptr, in_sp := span_of(words)
	P_Push :: struct {
		w:      u64,
		o:      u64,
		o8:     u32,
		uWidth: u32,
	}
	for engine in 0 ..< 2 {
		out := make([]u32, n, context.temp_allocator)
		out_ptr, out_sp := span_of(out)
		px := make([][4]u8, W * ((n + W - 1) / W), context.temp_allocator)
		imgs := []Storage_Image{{data = slice.to_bytes(px), width = W, height = len(px) / W, format = .Rgba8}}
		sps := [2]Gpu_Span{in_sp, out_sp}
		push := P_Push{w = in_ptr, o = out_ptr, o8 = 0, uWidth = W}
		sb, si := m.program.jit_body, m.program.jit_init
		if engine == 1 {
			m.program.jit_body, m.program.jit_init = nil, nil
		}
		run_compute(&m.program, mem.ptr_to_bytes(&push), {n / 64, 1, 1}, temp_scratch(), {spans = sps[:], images = imgs})
		m.program.jit_body, m.program.jit_init = sb, si
		bad := 0
		for x, i in xs {
			want := [4]u8{ref_unorm(x), ref_unorm(x * 0.25), ref_unorm(-x), 255}
			if (out[i] != ref_round(x) || px[i] != want) && bad < 8 {
				testing.expectf(t, false, "engine %d, x %v (%08x): round %08x want %08x, rgba8 %v want %v", engine, x, transmute(u32)x, out[i], ref_round(x), px[i], want)
				bad += 1
			}
		}
	}
}

// ---- layered bound images and the mip builder ---------------------------------------------

// A layered test image: `layers` images from make_test_image (one seed
// each, the same stride), each level's layers `pad` texels apart past a
// layer's rows (pad < 0: tightly, layer_stride 0), with sentinel bytes in
// the gaps and after the last layer; and each layer alone as a 2D image.
@(private = "file")
Layered_Test :: struct {
	im:    Channel_Image,
	views: [8]Channel_Image,
}

@(private = "file")
make_layered_image :: proc(format: Channel_Format, comps, w, h: int, mips: bool, layers, pad: int, seed: u32) -> (lt: Layered_Test) {
	tb := channel_texel_bytes(format, comps)
	src: [8]Channel_Image
	for k in 0 ..< layers {
		// Seeds of one parity: one level-0 stride.
		src[k] = make_test_image(format, comps, w, h, mips, seed + u32(2 * k))
	}
	n := 1 + len(src[0].levels)
	levels := make([]Channel_Level, n - 1, context.temp_allocator)
	for &v in lt.views[:layers] {
		v = src[0]
		v.levels = make([]Channel_Level, n - 1, context.temp_allocator)
	}
	lt.im = src[0]
	lt.im.layers = layers
	for l in 0 ..< n {
		bytes0, lw, lh, pitch := ref_level(&src[0], l)
		span := pitch * (lh - 1) + lw * tb
		lstride := pitch * lh if pad < 0 else span + pad * tb
		total := lstride * (layers - 1) + span
		buf := make([]u8, total + 64, context.temp_allocator)
		for &b in buf {
			b = 0x7f // a NaN half and float, 127 in bytes
		}
		for k in 0 ..< layers {
			b, _, _, _ := ref_level(&src[k], l)
			copy(buf[k * lstride:][:span], b[:span])
		}
		_ = bytes0
		ls := 0 if pad < 0 else lstride
		if l == 0 {
			if format == .F32 {
				lt.im.data = ([^]f32)(raw_data(buf))[:total / 4]
			} else {
				lt.im.pixels = buf[:total]
			}
			lt.im.layer_stride = ls
		} else {
			levels[l - 1] = {texels = buf[:total], width = lw, height = lh, stride = src[0].levels[l - 1].stride, layer_stride = ls}
		}
		for k in 0 ..< layers {
			v := &lt.views[k]
			if l == 0 {
				if format == .F32 {
					v.data = ([^]f32)(&buf[k * lstride])[:span / 4]
				} else {
					v.pixels = buf[k * lstride:][:span]
				}
			} else {
				v.levels[l - 1] = {texels = buf[k * lstride:][:span], width = lw, height = lh, stride = src[0].levels[l - 1].stride}
			}
		}
	}
	lt.im.levels = levels
	return
}

@(private = "file")
BOUND_LAYERS_SRC :: `#version 310 es
precision highp float;
uniform sampler2DArray s;
uniform sampler2DArray sFetch;
uniform vec4 uXform;
uniform vec4 uLod;
uniform float uZero;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
void main() {
    vec2 fc = gl_FragCoord.xy;
    ivec2 p = ivec2(fc);
    vec2 uv = fc * uXform.xy + uXform.zw;
    if (p.x == 0) uv.x = uZero / uZero;
    float lod = fc.x * uLod.x + fc.y * 0.37 + uLod.y;
    if (p.y == 1) lod = uZero / uZero;
    // Every tie from -1.5 to 5.5, a little either side of it, then NaN,
    // the infinities and huge values.
    float r = float(p.x % 15) * 0.5 - 1.5 + float(p.y % 3 - 1) * 1.2e-7 * max(1.0, abs(float(p.x % 15) * 0.5 - 1.5));
    if (p.y == 5) r = uZero / uZero;
    if (p.y == 6) r = 1.0 / uZero;
    if (p.y == 7) r = -1.0 / uZero;
    if (p.y == 8) r = fc.x * 1.0e9 - 3.0e9;
    if (p.y == 9) r = -0.0 * fc.x;
    int z = p.x % 6 - 1;
    if (p.y == 10) z = 2147483647;
    if (p.y == 11) z = -2147483647 - 1;
    o0 = texture(s, vec3(uv * (1.0 + fc.y * uLod.w), r), uLod.z);
    o1 = textureLod(s, vec3(uv, r), lod);
    o2 = textureGrad(s, vec3(uv, r), vec2(uLod.w * fc.x * 0.4, 0.003), vec2(0.002, uLod.w * fc.y * 0.5));
    o3 = texelFetch(sFetch, ivec3(p.x - 3, p.y - 2, z), (p.x + p.y) % 7 - 1);
}`

// Layered images in every format, filter, wrap and level count, with 1 to
// 5 layers tightly packed or apart: the JIT and the interpreter equal bit
// for bit and match texelFetch on the selected layer's 2D view (0 outside
// the layers), at ties of the layer coordinate, NaN, infinities and huge
// values, texelFetch in and out of the layers; sentinels around and
// between the layers catch reads outside them.
@(test)
test_bound_layers_rule :: proc(t: ^testing.T) {
	m, errs, ok := compile(BOUND_LAYERS_SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	W, H :: 30, 14
	Config :: struct {
		format: Channel_Format,
		comps:  int,
	}
	configs := [?]Config{{.F32, 1}, {.F32, 2}, {.F32, 4}, {.Rgba8, 4}, {.Gray8, 1}, {.Gray16, 1}, {.Rgba16f, 4}}
	TW, TH :: 11, 6
	xforms := [?][4]f32{{1.6 / W, 1.6 / H, -0.3, -0.3}, {80.0 / W, 70.0 / H, -40, -33}, {9.0 / W, 7.0 / H, 0.01, -0.02}}
	lods := [?][4]f32{{0.21, -1.3, 0, 0.11}, {0.05, 0.5, -0.75, 0.9}, {0.4, 2.0, 1.5, 0.02}}
	mismatches, n_cases := 0, 0
	for cfg, ci in configs {
		for filter in Channel_Filter {
			for wrap in ([2][2]Channel_Wrap{{.Clamp, .Clamp}, {.Repeat, .Clamp}}) {
				for mips in ([2]bool{false, true}) {
					for layers in ([?]int{1, 2, 5}) {
						for pad in ([?]int{-1, 3}) {
							lt := make_layered_image(cfg.format, cfg.comps, TW, TH, mips, layers, pad, u32(ci * 31 + int(filter) * 7 + int(mips) + layers * 3))
							lt.im.filter, lt.im.wrap = filter, wrap
							for &v in lt.views[:layers] {
								v.filter, v.wrap = filter, wrap
							}
							imgs := [2]Channel_Image{lt.im, lt.im}
							for xf_, xi in xforms {
								xf := xf_
								lx := lods[(xi + int(mips)) % len(lods)]
								set_uniform(m, block, "uXform", xf[:])
								set_uniform(m, block, "uLod", lx[:])
								set_uniform(m, block, "uZero", {0})
								outs: [2][4][][4]f32
								for &o in outs {
									for &tg in o {
										tg = make([][4]f32, W * H, context.temp_allocator)
									}
								}
								run_targets_fixed(m, block, W, H, outs[0][:], imgs[:])
								run_targets_interp_fixed(m, block, W, H, outs[1][:], imgs[:])
								n_cases += 1
								for target in 0 ..< 4 {
									wj := slice.reinterpret([]u32, outs[0][target])
									wv := slice.reinterpret([]u32, outs[1][target])
									for i in 0 ..< len(wj) {
										if wj[i] != wv[i] {
											if mismatches < 12 {
												testing.expectf(t, false, "%v/%d %v %v mips=%v layers=%d pad=%d xform %d target %d pixel (%d, %d) comp %d: jit %08x vm %08x",
													cfg.format, cfg.comps, filter, wrap, mips, layers, pad, xi, target, (i / 4) % W, i / 4 / W, i % 4, wj[i], wv[i])
											}
											mismatches += 1
											break
										}
									}
								}
								for py in 0 ..< H {
									for px in 0 ..< W {
										z := px % 6 - 1
										if py == 10 {
											z = 2147483647
										} else if py == 11 {
											z = -2147483648
										}
										want3: [4]f32
										if z >= 0 && z < layers {
											want3 = ref_bound_fetch_texel(&lt.views[z], px - 3, py - 2, (px + py) % 7 - 1)
										}
										want3 = canon_v4(want3)
										idx := py * W + px
										if transmute([4]u32)outs[0][3][idx] != transmute([4]u32)want3 {
											if mismatches < 12 {
												testing.expectf(t, false, "%v/%d layers=%d pad=%d o3 pixel (%d, %d): got %v, want %v",
													cfg.format, cfg.comps, layers, pad, px, py, outs[0][3][idx], want3)
											}
											mismatches += 1
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	testing.expectf(t, mismatches == 0, "%d mismatching targets in %d cases", mismatches, n_cases)
}

// The layer a sample reads, clamp(round_even(r), 0, layers - 1) with NaN
// as 0 (RADV's, measured with tools/gpu_parity's bound_layers), at the
// values that decide it, in both engines; textureSize's z is the layers.
@(test)
test_bound_layer_clamp :: proc(t: ^testing.T) {
	SRC :: `#version 310 es
precision highp float;
push P {
    readonly float* r;
    texture2DArray s;
    sampler smp;
} p;
layout(location = 0) out vec4 o;
void main() {
    ivec2 pos = ivec2(gl_FragCoord.xy);
    o = vec4(textureLod(p.s, p.smp, vec3(0.5, 0.5, p.r[pos.y * 8 + pos.x]), 0.0).x, vec3(textureSize(p.s, 0)));
}`
	m, errs, ok := compile(SRC, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	inf, nan := math.inf_f32(1), math.nan_f32()
	rs := [40]f32{
		nan, -nan, inf, -inf, -0.0, 0, 1e-45, -1e-45, 0.5, 0.49999997, 0.50000006, 1.5, 2.5, 3.5, 4.5, 5.5,
		6.5, 7.5, -0.5, -0.50000006, -1.5, 2147483520, -2147483520, 3e38, -3e38, 16777216, 16777218, 8388607.5, 6, 7, 8, 1.4999999,
		0, 0, 0, 0, 0, 0, 0, 0, // the signaling NaNs below
	}
	// Signaling NaNs of both signs read layer 0 too (on arm64 the clamp is
	// fmaxnm, which a signaling NaN would pass as NaN and then the last
	// layer).
	SNANS :: [?]u32{0x7f800001, 0xff800001, 0x7fa00000, 0xffbfffff, 0x7fbfffff, 0xff800100, 0x7f800001, 0xffa00000}
	for b, i in SNANS {
		rs[32 + i] = transmute(f32)b
	}
	ptr, sp := span_of(rs[:])
	sps := [1]Gpu_Span{sp}
	P_Push :: struct {
		r:   u64,
		s:   u32,
		smp: u32,
	}
	for layers in ([?]int{1, 2, 3, 7}) {
		px := make([]f32, layers, context.temp_allocator)
		for &v, i in px {
			v = f32(i)
		}
		im := channel_image(px, 1, 1)
		im.layers = layers
		texs := [1]Channel_Image{im}
		push := P_Push{r = ptr, s = 0, smp = oplat_sampler_index(im.filter, im.wrap)}
		for jit in ([2]bool{true, false}) {
			out := make([][4]f32, len(rs), context.temp_allocator)
			opts := Run_Options{spans = sps[:], textures = texs[:], samplers = OPLAT_SAMPLERS[:]}
			if jit {
				run_f32(&m.program, mem.ptr_to_bytes(&push), 8, 5, out, temp_scratch(), opts)
			} else {
				run_f32_interp(&m.program, mem.ptr_to_bytes(&push), 8, 5, out, temp_scratch(), opts)
			}
			for r, i in rs {
				want: f32
				if r == r {
					e := f32(math.round(f64(r)))
					if abs(f64(r) - math.trunc(f64(r))) == 0.5 {
						e = f32(2 * math.round(f64(r) / 2))
					}
					want = f32(i32(clamp(e, 0, f32(layers - 1))))
				}
				testing.expectf(t, transmute([4]u32)out[i] == transmute([4]u32)[4]f32{want, 1, 1, f32(layers)}, "layers %d jit=%v r=%v (%08x): got %v, want layer %v", layers, jit, r, transmute(u32)r, out[i], want)
			}
		}
	}
}

// Level sizes: channel_level_count and channel_levels_bytes for every
// shape, the layout's levels packed one after another, and a chain whose
// levels it lays out passes Channel_Image's checks.
@(test)
test_channel_level_sizes :: proc(t: ^testing.T) {
	Case :: struct {
		w, h, n: int,
	}
	cases := [?]Case{{1, 1, 1}, {2, 1, 2}, {1, 2, 2}, {3, 3, 2}, {4, 4, 3}, {5, 7, 3}, {37, 23, 6}, {1, 1025, 11}, {1920, 1080, 11}, {1 << 15, 1, 16}, {1 << 16, 3, 16}, {(1 << 20) + 1, 1, 16}}
	for c in cases {
		testing.expectf(t, channel_level_count(c.w, c.h) == c.n, "%dx%d: %d levels, want %d", c.w, c.h, channel_level_count(c.w, c.h), c.n)
	}
	for f in Channel_Format {
		for comps in ([?]int{1, 2, 4}) {
			if f != .F32 && comps != 1 {
				continue
			}
			tb := channel_texel_bytes(f, comps if f == .F32 else (4 if f == .Rgba8 || f == .Rgba16f else 1))
			for c in cases[:9] {
				for layers in ([?]int{0, 1, 3}) {
					want := 0
					for l in 1 ..< c.n {
						want += max(c.w >> uint(l), 1) * max(c.h >> uint(l), 1) * tb * max(layers, 1)
					}
					got := channel_levels_bytes(f, comps, c.w, c.h, c.n, layers)
					testing.expectf(t, got == want, "%v/%d %dx%d layers %d: %d bytes, want %d", f, comps, c.w, c.h, layers, got, want)
					words := make([]u32, got / 4 + 4, context.temp_allocator)
					buf := slice.to_bytes(words)
					levels := make([]Channel_Level, c.n - 1, context.temp_allocator)
					channel_levels_layout(levels, buf[:got], f, comps, c.w, c.h, layers)
					at := 0
					for lv, i in levels {
						l := uint(i + 1)
						n := max(c.w >> l, 1) * max(c.h >> l, 1) * tb * max(layers, 1)
						testing.expect(t, lv.width == max(c.w >> l, 1) && lv.height == max(c.h >> l, 1) && lv.stride == 0 && lv.layer_stride == 0)
						testing.expect(t, raw_data(lv.texels) == &buf[at] && len(lv.texels) == n)
						at += n
					}
					testing.expect(t, at == got)
				}
			}
		}
	}
}

// The builder's reference, independent of it: each axis's tap in integers
// (the centre's coordinate x = ((2d + 1) * sn - n) / 2n exactly, its
// weight round_even(128 * remainder / n)), the bilinear blend as a sum of
// the four texels times their weights' products, Odin's f16 conversion
// and round_even for the unsigned normalized formats.
@(private = "file")
ref_build_tap :: proc(d, sn, n: int) -> (i0, i1, w: int) {
	num := (2 * d + 1) * sn - n
	i := num / (2 * n)
	rem := num - i * 2 * n
	q, r := (128 * rem) / n, (128 * rem) % n
	if 2 * r > n || (2 * r == n && q % 2 == 1) {
		q += 1
	}
	if q == 256 {
		i, q = i + 1, 0
	}
	return min(i, sn - 1), min(i + 1, sn - 1), q
}

@(private = "file")
ref_read_texel :: proc(b: []u8, f: Channel_Format, comps, k: int) -> f64 {
	switch f {
	case .F32:     return f64((^f32)(&b[4 * k])^)
	case .Rgba8:   return f64(f32(b[k]) / 255)
	case .Gray8:   return f64(f32(b[0]) / 255)
	case .Gray16:  return f64(f32(u16(b[0]) | u16(b[1]) << 8) / 65535)
	case .Rgba16f: return f64(f32((^f16)(&b[2 * k])^))
	}
	return 0
}

@(private = "file")
ref_build_level :: proc(src: []u8, sw, sh, spitch: int, dst: []u8, dw, dh, dpitch: int, f: Channel_Format, comps: int) {
	tb := channel_texel_bytes(f, comps)
	nc := comps if f == .F32 else (4 if f == .Rgba8 || f == .Rgba16f else 1)
	for y in 0 ..< dh {
		y0, y1, wy := ref_build_tap(y, sh, dh)
		for x in 0 ..< dw {
			x0, x1, wx := ref_build_tap(x, sw, dw)
			for k in 0 ..< nc {
				c := [4]f64{
					ref_read_texel(src[y0 * spitch + x0 * tb:], f, comps, k), ref_read_texel(src[y0 * spitch + x1 * tb:], f, comps, k),
					ref_read_texel(src[y1 * spitch + x0 * tb:], f, comps, k), ref_read_texel(src[y1 * spitch + x1 * tb:], f, comps, k),
				}
				v := f32((c[0] * f64((256 - wx) * (256 - wy)) + c[1] * f64(wx * (256 - wy)) + c[2] * f64((256 - wx) * wy) + c[3] * f64(wx * wy)) / 65536)
				o := dst[y * dpitch + x * tb:]
				switch f {
				case .F32:
					(^f32)(&o[4 * k])^ = v
				case .Rgba16f:
					(^f16)(&o[2 * k])^ = f16(v)
				case .Rgba8, .Gray8, .Gray16:
					mx := 255.0 if f != .Gray16 else 65535.0
					y := f64(v) * mx
					r := math.round(y)
					if abs(y - math.trunc(y)) == 0.5 {
						r = 2 * math.round(y / 2)
					}
					if f == .Gray16 {
						o[0], o[1] = u8(u32(r)), u8(u32(r) >> 8)
					} else {
						o[k] = u8(u32(r))
					}
				}
			}
		}
	}
}

// channel_build_levels in every format at even, odd and 1-pixel sizes,
// with one and three layers, tightly packed and with row and layer
// padding: every level equals the independent reference bit for bit, the
// bytes between rows, between layers and after each level stay as they
// were, each layer builds as it would alone, even levels are the 2x2
// box's averages (F32), and a chain of 1x1 has nothing to build.
@(test)
test_channel_build_levels :: proc(t: ^testing.T) {
	Config :: struct {
		format: Channel_Format,
		comps:  int,
	}
	configs := [?]Config{{.F32, 1}, {.F32, 2}, {.F32, 4}, {.Rgba8, 4}, {.Gray8, 1}, {.Gray16, 1}, {.Rgba16f, 4}}
	// 513 x 5's first level is every tie; 1023 x 3's has centres within
	// 1/500 of a weight's tie (an f32 coordinate misses some); 600 x 3's
	// is wider than a run of columns.
	sizes := [?][2]int{{1, 1}, {2, 1}, {1, 2}, {1, 7}, {7, 1}, {2, 2}, {3, 3}, {5, 7}, {16, 8}, {37, 23}, {64, 32}, {513, 5}, {300, 2}, {3, 129}, {1023, 3}, {600, 3}}
	bad := 0
	for cfg, ci in configs {
		tb := channel_texel_bytes(cfg.format, cfg.comps)
		for sz in sizes {
			for layers in ([?]int{1, 3}) {
				for padded in ([2]bool{false, true}) {
					w, h := sz[0], sz[1]
					n := channel_level_count(w, h)
					// Level 0 and the levels, each row `rpad` texels and each
					// layer `lpad` bytes past its rows, sentinel bytes there.
					rpad, lpad := 2 if padded else 0, 3 * tb if padded else 0
					Lv :: struct {
						buf:            []u8,
						w, h, pitch:    int,
						lstride:        int,
					}
					lvs := make([]Lv, n, context.temp_allocator)
					state := u32(ci * 1000 + w * 7 + h * 13 + layers + int(padded))
					for &lv, l in lvs {
						lv.w, lv.h = max(w >> uint(l), 1), max(h >> uint(l), 1)
						lv.pitch = (lv.w + rpad) * tb
						lv.lstride = lv.pitch * lv.h + lpad
						lv.buf = make([]u8, lv.lstride * layers + 32, context.temp_allocator)
						for &b in lv.buf {
							b = 0xA5
						}
					}
					// Level 0's texels: random, finite (NaN and infinities
					// blend as the GPU's arithmetic does: not the point here).
					for k in 0 ..< layers {
						for y in 0 ..< h {
							row := lvs[0].buf[k * lvs[0].lstride + y * lvs[0].pitch:][:w * tb]
							#partial switch cfg.format {
							case .F32:
								for i := 0; i < len(row); i += 4 {
									state = state * 1664525 + 1013904223
									(^f32)(&row[i])^ = f32(i32(state >> 8) - (1 << 23)) / 1048576
								}
							case .Rgba16f:
								for i := 0; i < len(row); i += 2 {
									state = state * 1664525 + 1013904223
									(^f16)(&row[i])^ = f16(f32(i32(state >> 8) - (1 << 23)) / 1048576)
								}
							case:
								for &b in row {
									state = state * 1664525 + 1013904223
									b = u8(state >> 16)
								}
							}
						}
					}
					im := Channel_Image{format = cfg.format, components = cfg.comps if cfg.format == .F32 else 0, width = w, height = h, layers = layers}
					span0 := lvs[0].pitch * (h - 1) + w * tb
					total0 := lvs[0].lstride * (layers - 1) + span0
					if cfg.format == .F32 {
						im.data = ([^]f32)(raw_data(lvs[0].buf))[:(total0 + 3) / 4]
					} else {
						im.pixels = lvs[0].buf[:total0]
					}
					if padded {
						im.stride, im.layer_stride = lvs[0].pitch, lvs[0].lstride
					}
					levels := make([]Channel_Level, n - 1, context.temp_allocator)
					for &cl, i in levels {
						lv := lvs[i + 1]
						span := lv.pitch * (lv.h - 1) + lv.w * tb
						cl = {texels = lv.buf[:lv.lstride * (layers - 1) + span], width = lv.w, height = lv.h}
						if padded {
							cl.stride, cl.layer_stride = lv.pitch, lv.lstride
						}
					}
					im.levels = levels
					// The reference first, into copies (same sentinels).
					refs := make([][]u8, n, context.temp_allocator)
					refs[0] = lvs[0].buf
					for l in 1 ..< n {
						refs[l] = slice.clone(lvs[l].buf, context.temp_allocator)
						for k in 0 ..< layers {
							s, d := lvs[l - 1], lvs[l]
							ref_build_level(refs[l - 1][k * s.lstride:], s.w, s.h, s.pitch, refs[l][k * d.lstride:], d.w, d.h, d.pitch, cfg.format, cfg.comps)
						}
					}
					channel_build_levels(im)
					for l in 1 ..< n {
						if !slice.equal(lvs[l].buf, refs[l]) {
							if bad < 12 {
								first := 0
								for b, i in lvs[l].buf {
									if b != refs[l][i] {
										first = i
										break
									}
								}
								testing.expectf(t, false, "%v/%d %dx%d layers %d padded=%v level %d: first differing byte %d: %02x, want %02x", cfg.format, cfg.comps, w, h, layers, padded, l, first, lvs[l].buf[first], refs[l][first])
							}
							bad += 1
						}
					}
					// Even levels: the 2x2 averages.
					if cfg.format == .F32 && cfg.comps == 1 && n > 1 && w % 2 == 0 && h % 2 == 0 {
						l1 := lvs[1]
						for y in 0 ..< l1.h {
							for x in 0 ..< l1.w {
								s := lvs[0].buf[2 * y * lvs[0].pitch + 2 * x * 4:]
								s1 := lvs[0].buf[(2 * y + 1) * lvs[0].pitch + 2 * x * 4:]
								a := f64((^f32)(&s[0])^) + f64((^f32)(&s[4])^) + f64((^f32)(&s1[0])^) + f64((^f32)(&s1[4])^)
								got := (^f32)(&l1.buf[y * l1.pitch + x * 4])^
								testing.expectf(t, got == f32(a / 4), "%dx%d (%d, %d): %v, want the average %v", w, h, x, y, got, f32(a / 4))
							}
						}
					}
				}
			}
		}
	}
	testing.expectf(t, bad == 0, "%d levels differ from the reference", bad)
}

// channel_build_levels checks its image as a binding does.
@(test)
test_channel_build_levels_short :: proc(t: ^testing.T) {
	px := make([]u8, 8 * 8 * 4, context.temp_allocator)
	short := make([]u8, 4 * 4 * 4 - 1, context.temp_allocator)
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	channel_build_levels({format = .Rgba8, pixels = px, width = 8, height = 8, levels = {{texels = short, width = 4, height = 4}}})
}

@(test)
test_channel_build_levels_size :: proc(t: ^testing.T) {
	px := make([]u8, 8 * 8 * 4, context.temp_allocator)
	lv := make([]u8, 4 * 4 * 4, context.temp_allocator)
	testing.expect_assert_message(t, "oksl: Channel_Level l must be max(width >> l, 1) x max(height >> l, 1)")
	channel_build_levels({format = .Rgba8, pixels = px, width = 8, height = 8, levels = {{texels = lv, width = 4, height = 3}}})
}

// The builder's taps equal the integer reference: for every parent size
// sn up to 300 and every n <= sn (more than level sizes need), for every
// level size (n = max(sn >> 1, 1)) with sn up to 4096, every texel d, and
// for sampled sizes up to 2^31 - 4 at the first, last and random texels.
// Two pinned cases: 513 to 256 at d = 127, where the weight rounds up to
// 256 and is the next texel's 0, and 8,389,119 to 4,194,559 at d =
// 4,186,366, whose exact weight 127.49999988 an f64 coordinate rounds
// onto the tie 127.5 (and then to 128).
@(test)
test_channel_build_tap :: proc(t: ^testing.T) {
	bad := 0
	check :: proc(t: ^testing.T, d, sn, n: int, bad: ^int) {
		i0, i1, w := ref_build_tap(d, sn, n)
		got := build_tap(d, sn, n)
		if int(got.i0) != i0 || int(got.i1) != i1 || got.t != f64(w) / 256 {
			if bad^ < 10 {
				testing.expectf(t, false, "d %d sn %d n %d: {{%d, %d, %v}}, want {{%d, %d, %d / 256}}", d, sn, n, got.i0, got.i1, got.t, i0, i1, w)
			}
			bad^ += 1
		}
	}
	for sn in 1 ..= 300 {
		for n in 1 ..= sn {
			for d in 0 ..< n {
				check(t, d, sn, n, &bad)
			}
		}
	}
	for sn in 301 ..= 4096 {
		n := max(sn >> 1, 1)
		for d in 0 ..< n {
			check(t, d, sn, n, &bad)
		}
	}
	state := u64(0x9E3779B97F4A7C15)
	next :: proc(s: ^u64) -> u64 {
		s^ = s^ * 6364136223846793005 + 1442695040888963407
		return s^ >> 11
	}
	for _ in 0 ..< 20000 {
		sn := int(next(&state) % u64(int(max(i32)) - 4)) + 1
		n := max(sn >> 1, 1)
		for d in ([?]int{0, 1, n - 2, n - 1, int(next(&state) % u64(n))}) {
			if d >= 0 && d < n {
				check(t, d, sn, n, &bad)
			}
		}
	}
	testing.expectf(t, bad == 0, "%d taps differ from the reference", bad)
	fold := build_tap(127, 513, 256)
	testing.expectf(t, fold == Build_Tap{255, 256, 0}, "513 to 256 at 127: %v, want {{255, 256, 0}}", fold)
	tie := build_tap(4186366, 8389119, 4194559)
	testing.expectf(t, tie == Build_Tap{8372733, 8372734, 127.0 / 256}, "8389119 to 4194559 at 4186366: %v, want {{8372733, 8372734, 127 / 256}}", tie)
}

// Where the weight rounds up to 256 the builder reads the next texel with
// weight 0, as the reference: 513 x 1 to 256 x 1 at x = 127 reads l0[255]
// alone, so an infinite l0[254] beside it doesn't make NaN, and a -0.0 is
// kept.
@(test)
test_channel_build_levels_fold :: proc(t: ^testing.T) {
	l0 := make([]f32, 513, context.temp_allocator)
	for &v, i in l0 {
		v = f32(i)
	}
	l1 := make([]f32, 256, context.temp_allocator)
	levels := [1]Channel_Level{channel_level(l1, 256, 1)}
	im := channel_image(l0, 513, 1)
	im.levels = levels[:]
	l0[254], l0[255] = math.inf_f32(1), 7
	channel_build_levels(im)
	testing.expectf(t, l1[127] == 7, "inf beside the texel: %v, want 7", l1[127])
	nz := transmute(f32)u32(0x80000000)
	l0[254], l0[255], l0[256] = 1, nz, nz
	channel_build_levels(im)
	testing.expectf(t, transmute(u32)l1[127] == 0x80000000, "-0.0: %v (%08x), want -0.0", l1[127], transmute(u32)l1[127])
}

// channel_levels_bytes checks its format, F32 components and level count;
// channel_levels_layout its texels' alignment, so a []u8 from an arena
// fails there rather than in channel_build_levels; and a typed slice
// lays out as its bytes.
@(test)
test_channel_levels_bytes_format :: proc(t: ^testing.T) {
	testing.expect_assert_message(t, "oksl: channel_levels_bytes: invalid Channel_Format")
	_ = channel_levels_bytes(Channel_Format(5), 0, 8, 8, 4, 1)
}

@(test)
test_channel_levels_bytes_components :: proc(t: ^testing.T) {
	testing.expect_assert_message(t, "oksl: channel_levels_bytes: F32 components must be 1, 2 or 4")
	_ = channel_levels_bytes(.F32, 0, 8, 8, 4, 1)
}

@(test)
test_channel_levels_bytes_components_three :: proc(t: ^testing.T) {
	testing.expect_assert_message(t, "oksl: channel_levels_bytes: F32 components must be 1, 2 or 4")
	_ = channel_levels_bytes(.F32, 3, 8, 8, 4, 1)
}

@(test)
test_channel_levels_bytes_count :: proc(t: ^testing.T) {
	testing.expect(t, channel_levels_bytes(.Gray8, 0, 1 << 20, 1, CHANNEL_MAX_LEVELS, 1) == (1 << 20) - (1 << 5))
	testing.expect_assert_message(t, "oksl: channel_levels_bytes: more than 16 levels")
	_ = channel_levels_bytes(.Gray8, 0, 1 << 20, 1, CHANNEL_MAX_LEVELS + 1, 1)
}

@(test)
test_channel_levels_bytes_count_shift :: proc(t: ^testing.T) {
	testing.expect_assert_message(t, "oksl: channel_levels_bytes: more than 16 levels")
	_ = channel_levels_bytes(.Rgba8, 0, 8, 8, 100, 1)
}

@(test)
test_channel_levels_layout_typed :: proc(t: ^testing.T) {
	n := channel_levels_bytes(.Rgba16f, 0, 7, 5, 3, 2)
	texels := make([][4]f16, n / 8, context.temp_allocator)
	levels: [2]Channel_Level
	channel_levels_layout(levels[:], texels, .Rgba16f, 0, 7, 5, 2)
	base := uintptr(raw_data(texels))
	testing.expect(t, uintptr(raw_data(levels[0].texels)) == base && len(levels[0].texels) == 3 * 2 * 8 * 2)
	testing.expect(t, uintptr(raw_data(levels[1].texels)) == base + 96 && len(levels[1].texels) == 1 * 1 * 8 * 2)
	testing.expect(t, levels[1].width == 1 && levels[1].height == 1)
}

@(test)
test_channel_levels_layout_short :: proc(t: ^testing.T) {
	texels := make([][4]f16, 4 * 4 + 2 * 2 + 1 - 1, context.temp_allocator)
	levels: [3]Channel_Level
	testing.expect_assert_message(t, "oksl: channel_levels_layout texels are shorter than the levels")
	channel_levels_layout(levels[:], texels, .Rgba16f, 0, 8, 8, 1)
}

@(test)
test_channel_levels_layout_align_f32 :: proc(t: ^testing.T) {
	words := make([]u32, 64, context.temp_allocator)
	levels: [2]Channel_Level
	testing.expect_assert_message(t, "oksl: channel_levels_layout texels must be 4-byte aligned for F32, 2-byte for Gray16 and Rgba16f")
	channel_levels_layout(levels[:], slice.to_bytes(words)[2:], .F32, 1, 8, 8, 1)
}

@(test)
test_channel_levels_layout_align_half :: proc(t: ^testing.T) {
	words := make([]u32, 64, context.temp_allocator)
	levels: [2]Channel_Level
	testing.expect_assert_message(t, "oksl: channel_levels_layout texels must be 4-byte aligned for F32, 2-byte for Gray16 and Rgba16f")
	channel_levels_layout(levels[:], slice.to_bytes(words)[1:], .Gray16, 0, 8, 8, 1)
}

// Byte formats take any start, and F32 2-byte starts are refused: the
// alignment follows the format (Gray8, Rgba8 at an odd byte pass).
@(test)
test_channel_levels_layout_align_bytes :: proc(t: ^testing.T) {
	words := make([]u32, 64, context.temp_allocator)
	levels: [2]Channel_Level
	channel_levels_layout(levels[:], slice.to_bytes(words)[1:], .Gray8, 0, 8, 8, 1)
	channel_levels_layout(levels[:], slice.to_bytes(words)[1:], .Rgba8, 0, 8, 8, 1)
	channel_levels_layout(levels[:], slice.to_bytes(words)[2:], .Rgba16f, 0, 8, 8, 1)
	testing.expect(t, uintptr(raw_data(levels[0].texels)) == uintptr(raw_data(words)) + 2)
}

// Each level is checked for the image's layers: level 0 of a 2-layer
// image is valid, its level 1 too short for the second layer, or with
// layers overlapping.
@(test)
test_channel_image_ensure_level_layers_short :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, "#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec3(0.5), 0.0); }")
	px := make([]f32, 2 * 16, context.temp_allocator)
	l1 := make([]f32, 2 * 4 - 1, context.temp_allocator)
	levels := [1]Channel_Level{channel_level(l1, 2, 2)}
	im := channel_image(px[:], 4, 4)
	im.layers, im.levels = 2, levels[:]
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

@(test)
test_channel_image_ensure_level_layer_stride :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, "#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec3(0.5), 0.0); }")
	px := make([]f32, 2 * 16, context.temp_allocator)
	l1 := make([]f32, 2 * 4, context.temp_allocator)
	levels := [1]Channel_Level{channel_level(l1, 2, 2)}
	levels[0].layer_stride = 12
	im := channel_image(px[:], 4, 4)
	im.layers, im.levels = 2, levels[:]
	testing.expect_assert_message(t, "oksl: Channel_Image.layer_stride must be 0 or a multiple of the texel size, at least a layer's rows")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

// Layers with a layer stride shorter than a layer's rows, or texels short
// of the last layer, are rejected.
@(test)
test_channel_image_ensure_layer_stride :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, "#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec3(0.5), 0.0); }")
	px := make([]f32, 64, context.temp_allocator)
	im := channel_image(px[:], 4, 4)
	im.layers, im.layer_stride = 2, 60
	testing.expect_assert_message(t, "oksl: Channel_Image.layer_stride must be 0 or a multiple of the texel size, at least a layer's rows")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

@(test)
test_channel_image_ensure_layers_short :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, "#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec3(0.5), 0.0); }")
	px := make([]f32, 16 * 3 - 1, context.temp_allocator)
	im := channel_image(px[:], 4, 4)
	im.layers = 3
	testing.expect_assert_message(t, "oksl: Channel_Image texels are shorter than its rows")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

@(test)
test_channel_image_ensure_layers_range :: proc(t: ^testing.T) {
	m := compile_simple_frag_for_ensure(t, "#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = textureLod(s, vec3(0.5), 0.0); }")
	px := make([]f32, 16, context.temp_allocator)
	im := channel_image(px[:], 4, 4)
	im.layers = -1
	testing.expect_assert_message(t, "oksl: Channel_Image.layers out of range")
	run_f32_fixed(m, nil, 0, 0, nil, {im})
}

// texelFetch of a sampler2DArray (ivec3, its layer in z) in every backend:
// SPIR-V through spirv-val, MSL through its array helper, in fragment and
// compute shaders; on the CPU a 3-layer mipped image returns the fetched
// layer's texel inside [0, layers) and 0 outside it (JIT and interpreter);
// an ivec2 is no overload.
@(test)
test_texel_fetch_layers :: proc(t: ^testing.T) {
	FRAG :: `#version 310 es
precision highp float;
uniform sampler2DArray s;
uniform int uZ;
layout(location = 0) out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec3 q = ivec3(p, p.x * 3 - 7 + uZ);
    if (p.y == 3) q.z = 2147483647;
    o = texelFetch(s, q, p.y % 2) + vec4(textureSize(s, 1), 0.0);
}`
	COMP :: `#version 310 es
layout(local_size_x = 4) in;
push P { texture2DArray s; writeonly vec4* v; } p;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    p.v[i] = texelFetch(p.s, ivec3(i, 1, i - 1), 0);
}`
	for src, si in ([2]string{FRAG, COMP}) {
		stage: Stage = .Fragment if si == 0 else .Compute
		m, errs, ok := compile(src, {profile = .Glsl, stage = stage})
		defer destroy(m)
		if !testing.expectf(t, ok, "%v: %s", stage, format_errors(errs, context.temp_allocator)) {
			continue
		}
		if have_spirv_val() {
			expect_valid_spirv(t, "texelFetch layers", m.spirv)
		}
		testing.expectf(t, strings.contains(m.msl, "oksl_fetch_array(tables.tex2d_array[(") && !strings.contains(m.msl, "oksl_sample_level("), "%v MSL:\n%s", stage, m.msl)
	}
	mb, _, bad := compile("#version 310 es\nprecision highp float;\nuniform sampler2DArray s;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(0), 0); }", {profile = .Glsl, stage = .Fragment})
	destroy(mb)
	testing.expect(t, !bad)

	m, errs, ok := compile(FRAG, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	block := alloc_block(max(m.block_size, 16))
	set_uniform(m, block, "uZ", {2})
	px0 := make([][4]f32, 3 * 16 * 8, context.temp_allocator)
	px1 := make([][4]f32, 3 * 8 * 4, context.temp_allocator)
	for l in 0 ..< 3 {
		for yx in 0 ..< 16 * 8 {
			px0[l * 16 * 8 + yx] = {f32(l), 0, 0, 0}
		}
		for yx in 0 ..< 8 * 4 {
			px1[l * 8 * 4 + yx] = {f32(l), 1, 0, 0}
		}
	}
	lvl1 := [1]Channel_Level{channel_level(px1, 8, 4)}
	im := channel_image(px0, 16, 8)
	im.layers = 3
	im.levels = lvl1[:]
	texs := [1]Channel_Image{im}
	for jit in ([2]bool{true, false}) {
		out := make([][4]f32, 8 * 4, context.temp_allocator)
		if jit {
			run_f32_fixed(m, block, 8, 4, out, texs[:])
		} else {
			run_f32_interp_fixed(m, block, 8, 4, out, texs[:])
		}
		for y in 0 ..< 4 {
			for x in 0 ..< 8 {
				z := x * 3 - 7 + 2 if y != 3 else 2147483647
				want := [4]f32{f32(z) + 8, f32(y % 2) + 4, 3, 0} if z >= 0 && z < 3 else {8, 4, 3, 0}
				testing.expectf(t, out[y * 8 + x] == want, "jit=%v (%d, %d): %v, want %v", jit, x, y, out[y * 8 + x], want)
			}
		}
	}
}

// A SPIR-V module's instructions, and the ones with a result type and id
// by id.
@(private = "file")
Spv_Ins :: struct {
	op: Op,
	w:  []u32,
}

@(private = "file")
spv_decode :: proc(words: []u32) -> (all: []Spv_Ins, def: map[u32]Spv_Ins) {
	out := make([dynamic]Spv_Ins, context.temp_allocator)
	def = make(map[u32]Spv_Ins, context.temp_allocator)
	for i := 5; i < len(words) && words[i] >> 16 != 0; i += int(words[i] >> 16) {
		in_ := Spv_Ins{Op(words[i] & 0xffff), words[i + 1:i + int(words[i] >> 16)]}
		append(&out, in_)
		// Opcodes whose words start with a result type and id.
		#partial switch in_.op {
		case .Constant, .Constant_Composite, .Constant_Null, .Load, .Composite_Construct, .Composite_Extract, .Composite_Insert, .Image_Fetch, .Image, .Image_Query_Size_Lod, .Image_Query_Levels, .Bitcast, .I_Sub, .All, .Logical_And, .Select, .U_Less_Than:
			if len(in_.w) >= 2 {
				def[in_.w[1]] = in_
			}
		}
	}
	return out[:], def
}

// texelFetch's lowering in each backend, decoded: in SPIR-V each
// OpImageFetch reads the image at Lod lod' = select(lod < levels, lod, 0)
// (ULessThan, OpImageQueryLevels of the same image) and texel select(p' <
// size, p', 0) (ULessThan, OpImageQuerySizeLod at lod'), p' being
// insert(size.y - 1 - p.y) into p in the Shadertoy profile, and only an
// OpSelect of (all(p' < size) && lod < levels) takes it, against vec4(0);
// nothing samples. MSL calls a
// helper that checks the level before its size and the texel before
// read(). Every module through spirv-val.
@(test)
test_texel_fetch_lowering :: proc(t: ^testing.T) {
	Case :: struct {
		src:     string,
		profile: Profile,
		stage:   Stage,
		arr:     bool,
		fetches: int,
	}
	cases := [?]Case {
		{"#version 310 es\nprecision highp float;\nuniform sampler2D s;\nuniform int uL;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(gl_FragCoord.xy) - 3, uL); }", .Glsl, .Fragment, false, 1},
		{"#version 310 es\nprecision highp float;\nuniform sampler2D s;\nuniform uint uL;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(gl_FragCoord.xy) - 3, uL) * 2.0; }", .Glsl, .Fragment, false, 1},
		{"#version 310 es\nprecision highp float;\nuniform sampler2DArray a;\nuniform int uL;\nout vec4 o;\nvoid main() { ivec2 p = ivec2(gl_FragCoord.xy); o = texelFetch(a, ivec3(p, p.x - uL), uL); }", .Glsl, .Fragment, true, 1},
		{"#version 310 es\nuniform sampler2D s;\nuniform int uL;\nvoid main() { gl_Position = texelFetch(s, ivec2(gl_VertexID, uL), uL); }", .Glsl, .Vertex, false, 1},
		{"#version 310 es\nlayout(local_size_x = 8) in;\npush P { texture2D s; texture2DArray a; writeonly vec4* o; } p;\nvoid main() { int i = int(gl_GlobalInvocationID.x); p.o[i] = texelFetch(p.s, ivec2(i, 1), i - 2) + texelFetch(p.a, ivec3(i, 1, i), 0); }", .Glsl, .Compute, false, 2},
		{"void mainImage(out vec4 c, in vec2 f) { c = texelFetch(iChannel0, ivec2(f) - 3, int(f.x) % 4); }", .Shadertoy, .Fragment, false, 1},
	}
	for c in cases {
		flip := c.profile == .Shadertoy
		m, errs, ok := compile(c.src, {profile = c.profile, stage = c.stage})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s: %s", c.src, format_errors(errs, context.temp_allocator)) {
			continue
		}
		if have_spirv_val() {
			expect_valid_spirv(t, c.src, m.spirv)
		}

		// SPIR-V.
		all, def := spv_decode(m.spirv)
		is_const :: proc(def: map[u32]Spv_Ins, id: u32, v: u32) -> bool {
			c, ok := def[id]
			switch {
			case !ok:
				return false
			case c.op == .Constant:
				return len(c.w) == 3 && c.w[2] == v
			case c.op == .Constant_Null:
				return v == 0
			case c.op == .Constant_Composite:
				for k in c.w[2:] {
					if !is_const(def, k, v) {
						return false
					}
				}
				return true
			}
			return false
		}
		fetches, samples := 0, 0
		for in_ in all {
			if in_.op == .Image_Sample_Implicit_Lod || in_.op == .Image_Sample_Explicit_Lod {
				samples += 1
			}
			if in_.op != .Image_Fetch {
				continue
			}
			fetches += 1
			f := in_.w
			if !testing.expectf(t, len(f) == 6 && f[4] == 0x2, "%s: OpImageFetch %v", c.src, f) {
				continue
			}
			img, lodc, pc := f[2], f[5], f[3]
			testing.expectf(t, def[img].op == .Load, "%s: the image is no OpLoad", c.src)
			ls := def[lodc]
			ok = ls.op == .Select && is_const(def, ls.w[4], 0)
			lod_in := def[ls.w[2]] if ok else {}
			ok &&= lod_in.op == .U_Less_Than && lod_in.w[2] == ls.w[3] && def[lod_in.w[3]].op == .Image_Query_Levels && def[lod_in.w[3]].w[2] == img
			testing.expectf(t, ok, "%s: lod' is no select(lod < levels(image), lod, 0): %v %v", c.src, ls, lod_in)
			cs := def[pc]
			ok = cs.op == .Select && is_const(def, cs.w[4], 0)
			inside := def[cs.w[2]] if ok else {}
			size := def[inside.w[3]] if inside.op == .U_Less_Than else {}
			ok &&= inside.op == .U_Less_Than && inside.w[2] == cs.w[3] && size.op == .Image_Query_Size_Lod && size.w[2] == img && size.w[3] == lodc
			testing.expectf(t, ok, "%s: the texel is no select(p < size(image, lod'), p, 0): %v %v %v", c.src, cs, inside, size)
			if ok {
				ins := def[cs.w[3]]
				if flip {
					y := def[ins.w[2]] if ins.op == .Composite_Insert else {}
					hm1 := def[y.w[2]] if y.op == .I_Sub else {}
					h := def[hm1.w[2]] if hm1.op == .I_Sub else {}
					py := def[y.w[3]] if y.op == .I_Sub else {}
					ok = ins.op == .Composite_Insert && len(ins.w) == 5 && ins.w[4] == 1 && hm1.op == .I_Sub && is_const(def, hm1.w[3], 1) &&
					     h.op == .Composite_Extract && h.w[2] == size.w[1] && h.w[3] == 1 && py.op == .Composite_Extract && py.w[2] == ins.w[3] && py.w[3] == 1
					testing.expectf(t, ok, "%s: p' is no insert(size.y - 1 - p.y, p, 1): %v", c.src, ins)
				} else {
					testing.expectf(t, ins.op != .Composite_Insert, "%s: p flipped outside Shadertoy", c.src)
				}
			}
			// The one select taking the texel.
			users := 0
			for u in all {
				if u.op == .Select && len(u.w) == 5 && (u.w[3] == f[1] || u.w[4] == f[1]) {
					users += 1
					c4 := def[u.w[2]]
					and := def[c4.w[2]] if c4.op == .Composite_Construct && len(c4.w) == 6 else {}
					every := def[and.w[2]] if and.op == .Logical_And else {}
					ok = u.w[3] == f[1] && is_const(def, u.w[4], 0) && c4.op == .Composite_Construct && c4.w[3] == c4.w[2] && c4.w[4] == c4.w[2] && c4.w[5] == c4.w[2] &&
					     and.op == .Logical_And && every.op == .All && every.w[2] == cs.w[2] && and.w[3] == ls.w[2]
					testing.expectf(t, ok, "%s: the result is no select(all(p < size) && lod < levels, texel, 0): %v %v %v", c.src, u, c4, and)
				}
			}
			testing.expectf(t, users == 1, "%s: %d selects take the texel", c.src, users)
		}
		testing.expectf(t, fetches == c.fetches && samples == 0, "%s: %d OpImageFetch, %d samples", c.src, fetches, samples)

		// MSL.
		k := "oksl_fetch_array(" if c.arr else ("oksl_fetch_flip(" if flip else "oksl_fetch(")
		testing.expectf(t, strings.contains(m.msl, k) && !strings.contains(m.msl, ".sample("), "%s: MSL:\n%s", c.src, m.msl)
	}
	// The helpers (Metal can't be run here: tools/gpu_parity on a Mac).
	helpers := [3]string {
		"inline float4 oksl_fetch(texture2d<float> t, int2 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint2 q = uint2(p);\n\treturn q.x < t.get_width(l) && q.y < t.get_height(l) ? t.read(q, l) : float4(0.0f);\n}\n",
		"inline float4 oksl_fetch_array(texture2d_array<float> t, int3 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint3 q = uint3(p);\n\treturn q.x < t.get_width(l) && q.y < t.get_height(l) && q.z < t.get_array_size() ? t.read(q.xy, q.z, l) : float4(0.0f);\n}\n",
		"inline float4 oksl_fetch_flip(texture2d<float> t, int2 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint h = t.get_height(l);\n\tuint2 q = uint2(uint(p.x), h - 1u - uint(p.y));\n\treturn q.x < t.get_width(l) && q.y < h ? t.read(q, l) : float4(0.0f);\n}\n",
	}
	calls := [3]string{"oksl_fetch(tables.tex2d[(", "oksl_fetch_array(tables.tex2d_array[(", "oksl_fetch_flip(tables.tex2d[("}
	which := [3]int{0, 2, 5}
	for k in 0 ..< 3 {
		c := cases[which[k]]
		m, _, ok := compile(c.src, {profile = c.profile, stage = c.stage})
		defer destroy(m)
		if ok {
			testing.expectf(t, strings.count(m.msl, helpers[k]) == 1 && strings.contains(m.msl, calls[k]), "%s: MSL:\n%s", c.src, m.msl)
		}
	}
}

when JIT_ENABLED {

@(private = "file")
Abi_Check_State :: struct #align(16) {
	v_sentinel: [8][2]u64, // v8..v15 on arm64 (low 64 checked, high 64 dirtied)
	expected:   [20]u64,
	got:        [20]u64,
	bad_got:    [20]u64,
	bad_mask:   u64,
	calls:      u64,
	count:      int,
}

@(private = "file")
ABI_REG_NAMES :: [20]string {
	"x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28",
	"x29", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15", "sp",
} when JIT_A64 else [20]string {
	"rbx", "rbp", "r12", "r13", "r14", "r15", "rsp", "", "", "",
	"", "", "", "", "", "", "", "", "", "",
}

@(private = "file")
abi_record_check :: proc "c" (st: ^Abi_Check_State) {
	st.calls += 1
	for i in 0 ..< st.count {
		if st.got[i] != st.expected[i] {
			st.bad_mask |= u64(1) << uint(i)
			st.bad_got[i] = st.got[i]
		}
	}
}

@(private = "file")
abi_wrap_fn :: proc(orig_fn: rawptr, st: ^Abi_Check_State) -> (fn_ptr: rawptr, mem_slice: []u8) {
	when JIT_A64 {
		st.count = 20
		for i in 0 ..< 19 {
			st.expected[i] = 0x1122_3344_5566_7701 + u64(i) * 0x0101_0203_0405_0607
		}
		for i in 0 ..< 8 {
			st.v_sentinel[i] = {st.expected[11 + i], 0xdead_beef_cafe_0000 ~ (u64(i) * 0x1111_2222_3333_4444)}
		}
		e: Jit_Emitter
		e.buf = make([dynamic]u8, context.temp_allocator)
		// Save caller's callee-saved GPRs and d8..d15 (176-byte 16-aligned frame).
		ai(&e, 0xa9b57bfd) // stp x29, x30, [sp, #-176]!
		for p in 0 ..< 5 {
			r0 := u32(19 + p * 2)
			ai(&e, 0xa9000000 | u32((p + 1) * 2) << 15 | (r0 + 1) << 10 | (31 << 5) | r0)
		}
		for p in 0 ..< 4 {
			r0 := u32(8 + p * 2)
			ai(&e, 0x6d000000 | u32(12 + p * 2) << 15 | (r0 + 1) << 10 | (31 << 5) | r0)
		}
		exp_off := i32(offset_of(Abi_Check_State, expected))
		got_off := i32(offset_of(Abi_Check_State, got))
		v_off := i32(offset_of(Abi_Check_State, v_sentinel))
		a_mov_imm(&e, 9, u64(uintptr(st)))
		ai(&e, 0x910003ea) // add x10, sp, #0
		a_str_x(&e, 10, 9, exp_off + 19 * 8)
		for i in 0 ..< 10 {
			a_ldr_x(&e, u8(19 + i), 9, exp_off + i32(i) * 8)
		}
		a_ldr_x(&e, 29, 9, exp_off + 10 * 8)
		for i in 0 ..< 8 {
			a_ldr_q(&e, u8(8 + i), 9, v_off + i32(i) * 16)
		}
		a_mov_imm(&e, 16, u64(uintptr(orig_fn)))
		ai(&e, 0xd63f0000 | (16 << 5)) // blr x16

		// Capture returned sp, restore thunk sp at once, record all registers, verify.
		ai(&e, 0x910003ea) // add x10, sp, #0
		a_mov_imm(&e, 9, u64(uintptr(st)))
		a_ldr_x(&e, 11, 9, exp_off + 19 * 8)
		ai(&e, 0x91000000 | (11 << 5) | 31) // add sp, x11, #0
		for i in 0 ..< 10 {
			a_str_x(&e, u8(19 + i), 9, got_off + i32(i) * 8)
		}
		a_str_x(&e, 29, 9, got_off + 10 * 8)
		for i in 0 ..< 8 {
			ai(&e, 0xfd000000 | u32((got_off + i32(11 + i) * 8) / 8) << 10 | (9 << 5) | u32(8 + i))
		}
		a_str_x(&e, 10, 9, got_off + 19 * 8)
		a_mov_xx(&e, A_X0, 9)
		a_mov_imm(&e, 16, u64(uintptr(rawptr(abi_record_check))))
		ai(&e, 0xd63f0000 | (16 << 5)) // blr x16

		for p := 3; p >= 0; p -= 1 {
			r0 := u32(8 + p * 2)
			ai(&e, 0x6d400000 | u32(12 + p * 2) << 15 | (r0 + 1) << 10 | (31 << 5) | r0)
		}
		for p := 4; p >= 0; p -= 1 {
			r0 := u32(19 + p * 2)
			ai(&e, 0xa9400000 | u32((p + 1) * 2) << 15 | (r0 + 1) << 10 | (31 << 5) | r0)
		}
		ai(&e, 0xa8cb7bfd) // ldp x29, x30, [sp], #176
		ai(&e, 0xd65f03c0) // ret
		mem_slice = jit_map_code(e.buf[:])
		fn_ptr = raw_data(mem_slice)
	} else {
		st.count = 7
		for i in 0 ..< 6 {
			st.expected[i] = 0x1122_3344_5566_7701 + u64(i) * 0x0101_0203_0405_0607
		}
		xregs := [6]u8{GPR_RBX, GPR_RBP, GPR_R12, GPR_R13, GPR_R14, 15}
		buf := make([dynamic]u8, context.temp_allocator)
		emit_bytes(&buf, 0x55, 0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57) // push rbp, rbx, r12..r15
		emit_bytes(&buf, 0x48, 0x83, 0xEC, 0x08) // sub rsp, 8 -> rsp % 16 == 0
		emit_bytes(&buf, 0x48, 0x89, 0x3C, 0x24) // mov [rsp], rdi
		exp_off := i32(offset_of(Abi_Check_State, expected))
		got_off := i32(offset_of(Abi_Check_State, got))
		emit_bytes(&buf, 0x48, 0xB8)
		emit_u64(&buf, u64(uintptr(st)))
		emit_bytes(&buf, 0x48, 0x89)
		emit_modrm_mem(&buf, GPR_RSP, GPR_RAX, exp_off + 6 * 8)
		for reg, i in xregs {
			emit_bytes(&buf, 0x48 | ((reg & 8) >> 1), 0x8B)
			emit_modrm_mem(&buf, reg, GPR_RAX, exp_off + i32(i) * 8)
		}
		emit_bytes(&buf, 0x48, 0x8B, 0x3C, 0x24) // mov rdi, [rsp]
		emit_bytes(&buf, 0x48, 0xB8)
		emit_u64(&buf, u64(uintptr(orig_fn)))
		emit_bytes(&buf, 0xFF, 0xD0) // call rax

		emit_bytes(&buf, 0x49, 0x89, 0xE2) // mov r10, rsp
		emit_bytes(&buf, 0x48, 0xB8)
		emit_u64(&buf, u64(uintptr(st)))
		emit_bytes(&buf, 0x48, 0x8B)
		emit_modrm_mem(&buf, GPR_RSP, GPR_RAX, exp_off + 6 * 8)
		for reg, i in xregs {
			emit_bytes(&buf, 0x48 | ((reg & 8) >> 1), 0x89)
			emit_modrm_mem(&buf, reg, GPR_RAX, got_off + i32(i) * 8)
		}
		emit_bytes(&buf, 0x4C, 0x89)
		emit_modrm_mem(&buf, 10, GPR_RAX, got_off + 6 * 8)
		emit_bytes(&buf, 0x48, 0x89, 0xC7) // mov rdi, rax
		emit_bytes(&buf, 0x48, 0xB8)
		emit_u64(&buf, u64(uintptr(rawptr(abi_record_check))))
		emit_bytes(&buf, 0xFF, 0xD0) // call rax

		emit_bytes(&buf, 0x48, 0x83, 0xC4, 0x08)
		emit_bytes(&buf, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0x5D, 0xC3)
		mem_slice = jit_map_code(buf[:])
		fn_ptr = raw_data(mem_slice)
	}
	return
}

@(private = "file")
abi_expect_ok :: proc(t: ^testing.T, label: string, st: ^Abi_Check_State, loc := #caller_location) {
	testing.expectf(t, st.calls > 0, "%s: expected JIT calls > 0", label, loc = loc)
	names := ABI_REG_NAMES
	for i in 0 ..< st.count {
		if (st.bad_mask & (u64(1) << uint(i))) != 0 {
			testing.expectf(t, false, "%s: callee-saved %s clobbered: got %016x, want %016x", label, names[i], st.bad_got[i], st.expected[i], loc = loc)
		}
	}
}

@(private = "file")
abi_run_wrapped :: proc(t: ^testing.T, label: string, p: ^Program, invoke: proc(p: ^Program, user: rawptr), user: rawptr, expect_init: bool, loc := #caller_location) {
	testing.expectf(t, p.jit_body != nil, "%s: expected JIT compilation to succeed", label, loc = loc)
	if p.jit_body == nil {
		return
	}
	st: Abi_Check_State
	orig_init, orig_body := p.jit_init, p.jit_body
	wrap_body, mem_body := abi_wrap_fn(orig_body, &st)
	if !testing.expectf(t, mem_body != nil, "%s: mapping the body's thunk failed", label, loc = loc) {
		return
	}
	defer virtual.release(raw_data(mem_body), len(mem_body))
	wrap_init: rawptr
	mem_init: []u8
	if orig_init != nil {
		wrap_init, mem_init = abi_wrap_fn(orig_init, &st)
		if !testing.expectf(t, mem_init != nil, "%s: mapping the init's thunk failed", label, loc = loc) {
			return
		}
	}
	defer if mem_init != nil {
		virtual.release(raw_data(mem_init), len(mem_init))
	}
	testing.expectf(t, !expect_init || orig_init != nil, "%s: expected jit_init != nil", label, loc = loc)
	p.jit_body = wrap_body
	p.jit_init = wrap_init
	invoke(p, user)
	p.jit_body, p.jit_init = orig_body, orig_init
	abi_expect_ok(t, label, &st, loc = loc)
}

} // when JIT_ENABLED

@(test)
test_jit_abi_callee_saved :: proc(t: ^testing.T) {
	when JIT_ENABLED {
		if !jit_ready {
			return
		}

		// 1. Fragment: uniform init math, in-block math, matrix determinant/inverse,
		// dynamic array load/store, bound texture/textureLod/texelFetch, unbound texture.
		FRAG_SRC :: `#version 310 es
precision highp float;
uniform vec4 u;
uniform sampler2D s_mip;
uniform sampler2D s_lin;
uniform sampler2D s_gray;
uniform sampler2D s_cb;
float g_init = sin(0.7);
layout(location = 0) out vec4 o;
void main() {
    vec2 fc = gl_FragCoord.xy;
    float a[4];
    int idx = int(fc.x) & 3;
    a[0] = sin(fc.x * 0.25 + u.x + g_init);
    a[1] = pow(abs(fc.y) + 1.1, 0.35);
    a[2] = atan(fc.y + 0.5, fc.x + 1.0);
    a[3] = a[0] * 0.5 + a[1];
    a[idx] += 0.25;
    mat2 m = mat2(a[0] + 2.0, 0.3, -0.2, a[1] + 2.0);
    float d = determinant(inverse(m));
    vec4 t0 = texture(s_mip, fc * 0.125);
    vec4 t1 = textureLod(s_lin, fc * 0.0625, 0.0);
    vec4 t2 = texelFetch(s_gray, ivec2(fc), 0);
    vec4 t3 = texture(s_cb, fc * 0.125);
    o = t0 + t1 + t2 + t3 + vec4(a[idx & 3], d, u.y, 1.0);
}`
		fm, ferrs, fok := compile(FRAG_SRC, {profile = .Glsl, stage = .Fragment})
		defer destroy(fm)
		if !testing.expectf(t, fok, "frag compile: %s", format_errors(ferrs, context.temp_allocator)) {
			return
		}
		fblock := alloc_block(max(fm.block_size, 16))
		uval := [4]f32{0.35, -0.5, 1.25, 0.5}
		set_uniform(fm, fblock, "u", uval[:])
		im_mip := make_test_image(.Rgba8, 4, 16, 16, true, 17)
		im_mip.filter, im_mip.wrap = .Linear, {.Repeat, .Repeat}
		im_lin := make_test_image(.F32, 4, 8, 8, false, 23)
		im_lin.filter = .Linear
		im_gray := make_test_image(.Gray16, 1, 8, 8, false, 29)
		ftexs := [3]Channel_Image{im_mip, im_lin, im_gray}
		fp: Fixed_Push
		fpush, fopts := fixed_push(&fp, fm, fblock, ftexs[:])

		W :: 8
		H :: 4
		fout_jit := make([][4]f32, W * H, context.temp_allocator)
		fout_ref := make([][4]f32, W * H, context.temp_allocator)
		Frag_Ctx :: struct {push: []u8, out: [][4]f32, opts: Run_Options}
		fc_ctx := Frag_Ctx{fpush, fout_jit, fopts}
		abi_run_wrapped(t, "fragment_run_f32", &fm.program, proc(p: ^Program, user: rawptr) {
			c := (^Frag_Ctx)(user)
			run_f32(p, c.push, W, H, c.out, temp_scratch(), c.opts)
		}, &fc_ctx, true)
		orig_init, orig_body := fm.program.jit_init, fm.program.jit_body
		fm.program.jit_init, fm.program.jit_body = nil, nil
		run_f32(&fm.program, fpush, W, H, fout_ref, temp_scratch(), fopts)
		fm.program.jit_init, fm.program.jit_body = orig_init, orig_body
		testing.expectf(t, slice.equal(slice.reinterpret([]u32, fout_jit), slice.reinterpret([]u32, fout_ref)), "fragment_run_f32 mismatch vs interp")

		Q :: 6
		origin := [Q][2]i32{{0, 0}, {2, 0}, {0, 2}, {2, 2}, {4, 0}, {4, 2}}
		facing := [Q]bool{true, false, true, true, false, true}
		helpers := [Q]Quad_Lanes{{}, {2}, {}, {3}, {}, {}}
		shaded_jit := make([]Quad_Lanes, Q, context.temp_allocator)
		shaded_ref := make([]Quad_Lanes, Q, context.temp_allocator)
		ftarg_jit := make([][4]f32, Q * 4, context.temp_allocator)
		ftarg_ref := make([][4]f32, Q * 4, context.temp_allocator)
		RQ_Ctx :: struct {
			push:   []u8,
			quads:  Fragment_Quads,
			targs:  [1][][4]f32,
			shaded: []Quad_Lanes,
			opts:   Run_Options,
		}
		rq_ctx := RQ_Ctx{
			push   = fpush,
			quads  = {count = Q, origin = origin[:], front_facing = facing[:], helpers = helpers[:]},
			targs  = {ftarg_jit},
			shaded = shaded_jit,
			opts   = fopts,
		}
		abi_run_wrapped(t, "fragment_run_fragment", &fm.program, proc(p: ^Program, user: rawptr) {
			c := (^RQ_Ctx)(user)
			run_fragment(p, c.push, c.quads, c.targs[:], c.shaded, temp_scratch(), c.opts)
		}, &rq_ctx, true)
		fm.program.jit_init, fm.program.jit_body = nil, nil
		ref_targs := [1][][4]f32{ftarg_ref}
		run_fragment(&fm.program, fpush, rq_ctx.quads, ref_targs[:], shaded_ref, temp_scratch(), fopts)
		fm.program.jit_init, fm.program.jit_body = orig_init, orig_body
		testing.expectf(t, slice.equal(shaded_jit, shaded_ref) && slice.equal(slice.reinterpret([]u32, ftarg_jit), slice.reinterpret([]u32, ftarg_ref)), "fragment_run_fragment mismatch vs interp")

		// 2. Fragment early exit (Mask_Kill with all lanes discarded).
		KILL_SRC :: `#version 310 es
precision highp float;
uniform vec4 u;
uniform sampler2D s_lin;
layout(location = 0) out vec4 o;
void main() {
    float s = sin(gl_FragCoord.x + u.x);
    vec4 t = textureLod(s_lin, gl_FragCoord.xy * 0.125, 0.0);
    if (u.x > -1000.0) { discard; }
    o = t + vec4(s);
}`
		km, kerrs, kok := compile(KILL_SRC, {profile = .Glsl, stage = .Fragment})
		defer destroy(km)
		if !testing.expectf(t, kok, "kill compile: %s", format_errors(kerrs, context.temp_allocator)) {
			return
		}
		kblock := alloc_block(max(km.block_size, 16))
		set_uniform(km, kblock, "u", uval[:])
		ktexs := [1]Channel_Image{im_lin}
		kp: Fixed_Push
		kpush, kopts := fixed_push(&kp, km, kblock, ktexs[:])
		kout := make([][4]f32, W * H, context.temp_allocator)
		kfc := Frag_Ctx{kpush, kout, kopts}
		abi_run_wrapped(t, "fragment_kill_run_f32", &km.program, proc(p: ^Program, user: rawptr) {
			c := (^Frag_Ctx)(user)
			run_f32(p, c.push, W, H, c.out, temp_scratch(), c.opts)
		}, &kfc, false)
		k_shaded := make([]Quad_Lanes, Q, context.temp_allocator)
		k_targ := make([][4]f32, Q * 4, context.temp_allocator)
		krq := RQ_Ctx{push = kpush, quads = {count = Q, origin = origin[:]}, targs = {k_targ}, shaded = k_shaded, opts = kopts}
		abi_run_wrapped(t, "fragment_kill_run_fragment", &km.program, proc(p: ^Program, user: rawptr) {
			c := (^RQ_Ctx)(user)
			run_fragment(p, c.push, c.quads, c.targs[:], c.shaded, temp_scratch(), c.opts)
		}, &krq, false)

		// 3. Vertex (16 vertices = 2 batches): uniform init, math builtins, bound textureLod + texelFetch.
		VERT_SRC :: `#version 310 es
push P {
    vec4 u;
    texture2D s_mip;
    texture2D s_lin;
    sampler smp;
    readonly vec4* pos;
    readonly vec2* uv;
} p;
float g_v = pow(1.5, 2.5);
layout(location = 0) out vec4 v_out;
void main() {
    vec4 a_pos = p.pos[gl_VertexID];
    vec2 a_uv = p.uv[gl_VertexID];
    float x = sin(a_pos.x + p.u.x + g_v);
    float y = atan(a_pos.y + 1.0, a_pos.z + 2.0);
    vec4 t0 = textureLod(p.s_lin, p.smp, a_uv, 0.0);
    vec4 t1 = texelFetch(p.s_mip, ivec2(gl_VertexID & 15, (gl_VertexID >> 1) & 7), gl_VertexID & 1);
    gl_Position = vec4(x, y, a_pos.z, 1.0);
    v_out = t0 + t1 + vec4(x, y, float(gl_VertexID), g_v);
}`
		vm, verrs, vok := compile(VERT_SRC, {profile = .Glsl, stage = .Vertex})
		defer destroy(vm)
		if !testing.expectf(t, vok, "vert compile: %s", format_errors(verrs, context.temp_allocator)) {
			return
		}
		VCOUNT :: 16
		vpos_in := make([][4]f32, VCOUNT, context.temp_allocator)
		vuv_in := make([][2]f32, VCOUNT, context.temp_allocator)
		for i in 0 ..< VCOUNT {
			vpos_in[i] = {f32(i) * 0.25, f32(i) * 0.5 + 1.0, f32(i % 5) + 0.5, 1.0}
			vuv_in[i] = {f32(i) / 16.0, f32((i * 3) % 16) / 16.0}
		}
		pos_ptr, pos_sp := span_of(vpos_in)
		uv_ptr, uv_sp := span_of(vuv_in)
		V_Push :: struct {
			u:     [4]f32,
			s_mip: u32,
			s_lin: u32,
			smp:   u32,
			_pad:  u32,
			pos:   u64,
			uv:    u64,
		}
		vpush_val := V_Push{
			u     = uval,
			s_mip = 0,
			s_lin = 1,
			smp   = oplat_sampler_index(im_lin.filter, im_lin.wrap),
			pos   = pos_ptr,
			uv    = uv_ptr,
		}
		vpush := mem.ptr_to_bytes(&vpush_val)
		vpos_jit := make([][4]f32, VCOUNT, context.temp_allocator)
		vpos_ref := make([][4]f32, VCOUNT, context.temp_allocator)
		vary_jit := make([]f32, VCOUNT * vm.varying_floats, context.temp_allocator)
		vary_ref := make([]f32, VCOUNT * vm.varying_floats, context.temp_allocator)
		vsps := [2]Gpu_Span{pos_sp, uv_sp}
		vtexs := [2]Channel_Image{im_mip, im_lin}
		vopts := Run_Options{spans = vsps[:], textures = vtexs[:], samplers = OPLAT_SAMPLERS[:]}
		Vert_Ctx :: struct {
			push: []u8,
			pos:  [][4]f32,
			vary: []f32,
			opts: Run_Options,
		}
		vc := Vert_Ctx{vpush, vpos_jit, vary_jit, vopts}
		abi_run_wrapped(t, "vertex", &vm.program, proc(p: ^Program, user: rawptr) {
			c := (^Vert_Ctx)(user)
			run_vertex(p, c.push, VCOUNT, c.pos, c.vary, temp_scratch(), c.opts)
		}, &vc, true)
		v_init, v_body := vm.program.jit_init, vm.program.jit_body
		vm.program.jit_init, vm.program.jit_body = nil, nil
		run_vertex(&vm.program, vpush, VCOUNT, vpos_ref, vary_ref, temp_scratch(), vopts)
		vm.program.jit_init, vm.program.jit_body = v_init, v_body
		testing.expectf(t, slice.equal(slice.reinterpret([]u32, vpos_jit), slice.reinterpret([]u32, vpos_ref)) && slice.equal(slice.reinterpret([]u32, vary_jit), slice.reinterpret([]u32, vary_ref)), "vertex mismatch vs interp")

		// 4. Compute: storage buffers, atomics, shared memory, storage image load/store/size,
		// math helper, bound + unbound texture ops.
		COMP_SRC :: `#version 310 es
layout(local_size_x = 8) in;
push P {
    vec4 u;
    texture2D s_mip;
    texture2D s_cb;
    sampler smp;
    uint* d;
    layout(rgba8) image2D img_in;
    layout(rgba16f) writeonly image2D img_out;
} p;
shared float sh[16];
void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationIndex;
    float s = sin(float(gid) * 0.3 + p.u.x) + pow(float(lid) + 1.5, 0.25);
    sh[lid] = s;
    float loaded = sh[lid ^ 1u] + uintBitsToFloat(p.d[gid]);
    ivec2 sz = imageSize(p.img_in);
    vec4 px = imageLoad(p.img_in, ivec2(int(gid) % sz.x, 0));
    vec4 btex = textureLod(p.s_mip, p.smp, vec2(float(gid) * 0.0625, 0.25), 0.0);
    vec4 ctex = textureLod(p.s_cb, p.smp, vec2(float(gid) * 0.125, 0.5), 1.0) + texelFetch(p.s_cb, ivec2(int(gid) & 7, 0), 0);
    vec4 res = px + btex + ctex + vec4(loaded, s, float(sz.x), 1.0);
    imageStore(p.img_out, ivec2(int(gid), 0), res);
    uint old = atomicAdd(p.d[gid], 1u);
    p.d[16u + gid] = old + floatBitsToUint(res.x);
}`
		cm, cerrs, cok := compile(COMP_SRC, {profile = .Glsl, stage = .Compute})
		defer destroy(cm)
		if !testing.expectf(t, cok, "compute compile: %s", format_errors(cerrs, context.temp_allocator)) {
			return
		}
		img_in_px := make([]u8, 8 * 4, context.temp_allocator)
		for i in 0 ..< len(img_in_px) {
			img_in_px[i] = u8((i * 29 + 7) & 255)
		}
		img_in := Storage_Image{width = 8, height = 1, format = .Rgba8, data = img_in_px}
		C_Push :: struct {
			u:       [4]f32,
			s_mip:   u32,
			s_cb:    u32,
			smp:     u32,
			_pad:    u32,
			d:       u64,
			img_in:  u32,
			img_out: u32,
		}
		run_comp_case :: proc(t: ^testing.T, p: ^Program, uval: [4]f32, im_mip: Channel_Image, img_in: Storage_Image, jit: bool) -> ([]u32, []u8) {
			buf := make([]u32, 32, context.temp_allocator)
			for i in 0 ..< 16 {
				buf[i] = transmute(u32)(f32(i) * 0.25 + 0.5)
			}
			bptr, bsp := span_of(buf)
			out_px := make([]u8, 16 * 8, context.temp_allocator)
			img_out := Storage_Image{width = 16, height = 1, format = .Rgba16f, data = out_px}
			imgs := [2]Storage_Image{img_in, img_out}
			csps := [1]Gpu_Span{bsp}
			ctexs := [1]Channel_Image{im_mip}
			cpush_val := C_Push{
				u       = uval,
				s_mip   = 0,
				s_cb    = 1,
				smp     = oplat_sampler_index(im_mip.filter, im_mip.wrap),
				d       = bptr,
				img_in  = 0,
				img_out = 1,
			}
			cpush := mem.ptr_to_bytes(&cpush_val)
			copts := Run_Options{
				spans    = csps[:],
				images   = imgs[:],
				textures = ctexs[:],
				samplers = OPLAT_SAMPLERS[:],
			}
			Comp_Ctx :: struct {push: []u8, opts: Run_Options}
			cc := Comp_Ctx{cpush, copts}
			if jit {
				abi_run_wrapped(t, "compute", p, proc(pr: ^Program, user: rawptr) {
					c := (^Comp_Ctx)(user)
					run_compute(pr, c.push, {2, 1, 1}, temp_scratch(), c.opts)
				}, &cc, false)
			} else {
				o_init, o_body := p.jit_init, p.jit_body
				p.jit_init, p.jit_body = nil, nil
				run_compute(p, cpush, {2, 1, 1}, temp_scratch(), copts)
				p.jit_init, p.jit_body = o_init, o_body
			}
			return buf, out_px
		}
		db_jit, px_jit := run_comp_case(t, &cm.program, uval, im_mip, img_in, true)
		db_ref, px_ref := run_comp_case(t, &cm.program, uval, im_mip, img_in, false)
		testing.expectf(t, slice.equal(db_jit, db_ref) && slice.equal(px_jit, px_ref), "compute mismatch vs interp")
	}
}

// A fragment shader whose 2,400 values are all live at its end, so its
// slots reach past what an arm64 ldp's or ldr's offset does (2047 * 32
// bytes on, a_pair_mem adds the offset in x17), each through sin, whose
// helper reads the slots at the addresses the JIT should use, and each
// taking its pixel's x again (sin's chain alone forgets it, making every
// lane of a row alike): the JIT against the interpreter bit for bit.
@(test)
test_jit_far_slots :: proc(t: ^testing.T) {
	N :: 2400
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "#version 310 es\nprecision highp float;\nlayout(location = 0) out vec4 o;\nvoid main() {\n    float v0 = gl_FragCoord.x * 0.001;\n")
	for i in 1 ..< N {
		fmt.sbprintf(&b, "    float v%d = sin(v%d) + gl_FragCoord.x * %d.0 + gl_FragCoord.y;\n", i, i - 1, i % 7 + 1)
	}
	strings.write_string(&b, "    float s = 0.0;\n")
	for i in 0 ..< N {
		fmt.sbprintf(&b, "    s = s * 0.5 + v%d;\n", i)
	}
	fmt.sbprintf(&b, "    o = vec4(s, v0, v%d, v%d);\n}}\n", N / 2, N - 1)
	m, errs, ok := compile(strings.to_string(b), {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	if !testing.expectf(t, ok, "compile failed:\n%s", format_errors(errs, context.temp_allocator)) {
		return
	}
	testing.expectf(t, m.program.num_slots > 2048, "%d slots, want more than 2048", m.program.num_slots)
	when JIT_ENABLED {
		if jit_ready {
			testing.expect(t, m.program.jit_body != nil)
		}
	}
	W, H :: 16, 8
	oj := make([][4]f32, W * H, context.temp_allocator)
	oi := make([][4]f32, W * H, context.temp_allocator)
	run_f32(&m.program, nil, W, H, oj, temp_scratch())
	run_f32_interp(&m.program, nil, W, H, oi, temp_scratch(), {})
	for i in 0 ..< W * H {
		testing.expectf(t, transmute([4]u32)oj[i] == transmute([4]u32)oi[i], "pixel %d: jit %v, interp %v", i, oj[i], oi[i])
	}
}

// a_patch at each arm64 branch form's range ends: within it the distance is
// encoded and the other bits kept, one word past it marks the program
// unsupported.
@(test)
test_jit_a64_patch_range :: proc(t: ^testing.T) {
	when JIT_A64 {
		Form :: struct {
			name:  string,
			emit:  proc(e: ^Jit_Emitter) -> int,
			bits:  uint,
			shift: uint,
		}
		forms := [6]Form {
			{"b", proc(e: ^Jit_Emitter) -> int {return a_branch(e, -1)}, 26, 0},
			{"bl", proc(e: ^Jit_Emitter) -> int {
				calls := make([dynamic]int, context.temp_allocator)
				a_bl(e, &calls)
				return calls[0]
			}, 26, 0},
			// The cbz x15 to an unbound channel's stub (jit_emit_fn).
			{"cbz x", proc(e: ^Jit_Emitter) -> int {ai(e, 0xb400000f); return 0}, 19, 5},
			{"b.ne", proc(e: ^Jit_Emitter) -> int {return a_branch(e, 1)}, 19, 5},
			{"cbnz", proc(e: ^Jit_Emitter) -> int {return a_cbz(e, 11, true)}, 19, 5},
			{"tbz", proc(e: ^Jit_Emitter) -> int {return a_tbz(e, 3, 5, false)}, 14, 5},
		}
		for f in forms {
			half := 1 << (f.bits - 1)
			for d in ([4]int{-half - 1, -half, half - 1, half}) {
				e: Jit_Emitter
				defer delete(e.buf)
				pos := f.emit(&e)
				before := transmute(u32)[4]u8{e.buf[0], e.buf[1], e.buf[2], e.buf[3]}
				a_patch(&e, pos, pos + 4 * d)
				w := transmute(u32)[4]u8{e.buf[0], e.buf[1], e.buf[2], e.buf[3]}
				in_range := d >= -half && d < half
				testing.expectf(t, e.unsupported == !in_range, "%s by %d words: unsupported %v", f.name, d, e.unsupported)
				if in_range {
					field := u32(1 << f.bits - 1) << f.shift
					imm := int(i32((w & field) >> f.shift << (32 - f.bits)) >> (32 - f.bits))
					testing.expectf(t, imm == d && w &~ field == before &~ field, "%s by %d words: %08x (from %08x)", f.name, d, w, before)
				}
			}
		}
	}
}

// pow's lowering with a literal whole exponent n from 2 to POW_INT_MAX
// (pow_int_exponent): n - 1 multiplies in SPIR-V (no GLSL.std.450 Pow), MSL
// (oksl_powi<n>, no pow) and the CPU program (n - 1
// F_Mul, no F_Fn2), for a scalar, vectors of literal n's (float and int) and
// both ends of the range; both CPU engines give (-0.5)^n exactly. Past the
// range (6), a fraction, a negative, 1, 0, a uniform and a vector of different
// n's stay pow. Every module through spirv-val.
@(test)
test_pow_int_lowering :: proc(t: ^testing.T) {
	Case :: struct {
		expr: string,
		n:    int,
	}
	cases := [?]Case{
		{"vec4(pow(u.x, 2.0))", 2},
		{"vec4(pow(u.xy, vec2(2.0)), 0.0, 1.0)", 2},
		{"vec4(pow(u.xyz, vec3(2.0, 2.0, 2.0)), 1.0)", 2},
		{"vec4(pow(u.xy, vec2(2)), 0.0, 1.0)", 2},
		{"vec4(pow(u.x, 3.0))", 3},
		{"vec4(pow(u.x, 5.0))", 5},
		{"vec4(pow(u.xyz, vec3(4.0)), 1.0)", 4},
		{"vec4(pow(u.xy, vec2(5, 5)), 0.0, 1.0)", 5},
		{"vec4(pow(u.x, 6.0))", 0},
		{"vec4(pow(u.x, 2.5))", 0},
		{"vec4(pow(u.x, -2.0))", 0},
		{"vec4(pow(u.x, 1.0))", 0},
		{"vec4(pow(u.x, 0.0))", 0},
		{"vec4(pow(u.x, u.w))", 0},
		{"vec4(pow(u.xy, vec2(2.0, 3.0)), 0.0, 1.0)", 0},
	}
	for c in cases {
		src := fmt.tprintf("#version 310 es\nprecision highp float;\nuniform vec4 u;\nlayout(location = 0) out vec4 o;\nvoid main() {{ o = %s; }}\n", c.expr)
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%s: %s", c.expr, format_errors(errs, context.temp_allocator)) {
			continue
		}
		if have_spirv_val() {
			expect_valid_spirv(t, c.expr, m.spirv)
		}
		lowered := c.n != 0
		all, _ := spv_decode(m.spirv)
		pows, fmuls := 0, 0
		for in_ in all {
			if in_.op == .Ext_Inst && len(in_.w) >= 4 && in_.w[3] == u32(Glsl.Pow) {
				pows += 1
			}
			if in_.op == .F_Mul {
				fmuls += 1
			}
		}
		testing.expectf(t, pows == (0 if lowered else 1) && fmuls == max(c.n - 1, 0), "%s: SPIR-V %d Pow, %d FMul", c.expr, pows, fmuls)
		powi := fmt.tprintf("oksl_powi<%d>(", c.n)
		testing.expectf(t, strings.count(m.msl, "pow(") == (0 if lowered else 1) && strings.contains(m.msl, "oksl_powi<") == lowered && (!lowered || strings.contains(m.msl, powi)), "%s: MSL\n%s", c.expr, m.msl)
		fn2s, vmuls := 0, 0
		for in_ in m.program.code {
			#partial switch in_.op {
			case .F_Fn2:
				fn2s += 1
			case .F_Mul:
				vmuls += 1
			}
		}
		testing.expectf(t, fn2s == (0 if lowered else 1) && vmuls == max(c.n - 1, 0), "%s: CPU %d F_Fn2, %d F_Mul", c.expr, fn2s, vmuls)
		if lowered {
			block := alloc_block(max(m.block_size, 16))
			uv := [4]f32{-0.5, -1.5, -3.0, 2.0}
			set_uniform(m, block, "u", uv[:])
			want := f32(1)
			for _ in 0 ..< c.n {
				want *= -0.5
			}
			for engine in 0 ..< 2 {
				out: [8][4]f32
				if engine == 0 {
					run_f32_fixed(m, block, 8, 1, out[:], nil)
				} else {
					run_f32_interp_fixed(m, block, 8, 1, out[:], nil)
				}
				testing.expectf(t, out[0].x == want, "%s engine %d: %v, want %v", c.expr, engine, out[0], want)
			}
		}
	}
}

// The JIT's fast fragment write with sample masks (o3d's main pass): float
// targets and a gl_SampleMask[0] the shader writes, or none (every sample),
// against the interpreter, with discards, helper lanes, a pair partly
// alive and a single quad left at the end, sentinels where nothing may be
// written.
@(test)
test_fragment_sample_mask_fast :: proc(t: ^testing.T) {
	srcs := [2]string{
		"#version 310 es\nprecision highp float;\nlayout(location = 0) out vec4 c;\nvoid main() {\n    ivec2 p = ivec2(gl_FragCoord.xy);\n    if (((p.x * 7 + p.y * 3) % 5) == 0) discard;\n    gl_SampleMask[0] = (p.x + 3 * p.y) & 15;\n    c = vec4(gl_FragCoord.xy, 0.5, 1.0);\n}\n",
		"#version 310 es\nprecision highp float;\nlayout(location = 0) out vec4 c;\nvoid main() {\n    ivec2 p = ivec2(gl_FragCoord.xy);\n    if (((p.x * 7 + p.y * 3) % 5) == 0) discard;\n    c = vec4(gl_FragCoord.xy, 0.25, 1.0);\n}\n",
	}
	Q :: 7
	SENT :: u32(0xDEAD_BEEF)
	origin: [Q][2]i32
	helpers: [Q]Quad_Lanes
	for q in 0 ..< Q {
		origin[q] = {i32(q * 2), i32(q & 1) * 2}
		helpers[q] = transmute(Quad_Lanes)u8((q * 5) & 0xF) if q != 2 else {}
	}
	for src, si in srcs {
		m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		if !testing.expectf(t, ok, "%d: %s", si, format_errors(errs, context.temp_allocator)) {
			continue
		}
		// No JIT (or -define:OKSL_JIT=false): nothing to compare.
		if m.program.jit_body == nil {
			continue
		}
		p_int := m.program
		p_int.jit_body, p_int.jit_init = nil, nil
		block := alloc_block(max(m.block_size, 16))
		for qc in ([]int{1, 2, 3, Q}) {
			for use_helpers in ([2]bool{false, true}) {
				quads := Fragment_Quads{count = qc, origin = origin[:qc], helpers = helpers[:qc] if use_helpers else nil}
				outs: [2][Q * 4][4]f32
				masks: [2][Q * 4]u32
				shaded: [2][Q]Quad_Lanes
				for e in 0 ..< 2 {
					for i in 0 ..< Q * 4 {
						outs[e][i] = transmute([4]f32)[4]u32{SENT, SENT, SENT, SENT}
						masks[e][i] = SENT
					}
					targets := [1][][4]f32{outs[e][:qc * 4]}
					run_fragment(&m.program if e == 0 else &p_int, block, quads, targets[:], shaded[e][:qc], temp_scratch(), {}, masks[e][:qc * 4])
				}
				testing.expectf(t, shaded[0] == shaded[1], "%d qc=%d h=%v: shaded %v, interpreter %v", si, qc, use_helpers, shaded[0], shaded[1])
				testing.expectf(t, masks[0] == masks[1], "%d qc=%d h=%v: masks %x, interpreter %x", si, qc, use_helpers, masks[0], masks[1])
				testing.expectf(t, transmute([Q * 4][4]u32)outs[0] == transmute([Q * 4][4]u32)outs[1], "%d qc=%d h=%v: targets differ", si, qc, use_helpers)
			}
		}
	}
}

@(test)
test_cpu_dead_struct_and_rebuild :: proc(t: ^testing.T) {
	src := `#version 310 es
precision highp float;
struct Big {
	vec4 a;
	mat4 m0;
	mat4 m1;
	vec4 pad[6];
	float tail;
};
uniform vec4 uVal;
layout(location = 0) out vec4 o;
float pick(Big s) {
	return s.a.y + s.tail;
}
void main() {
	Big b = Big(
		vec4(uVal.x * 2.0, uVal.y + 3.0, sin(uVal.z), cos(uVal.w)),
		mat4(uVal.x), mat4(uVal.y),
		vec4[6](vec4(1.0), vec4(2.0), vec4(3.0), vec4(4.0), vec4(5.0), vec4(6.0)),
		uVal.w * 4.0
	);
	Big mut_b = b;
	mut_b.m0[0] = vec4(99.0);
	mut_b.tail += 1.5;
	o = vec4(pick(b), mut_b.a.y, mut_b.tail, 1.0);
}
`
	m, errs, ok := compile(src, {profile = .Glsl, stage = .Fragment})
	defer destroy(m)
	testing.expectf(t, ok, "compile failed: %s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	// Big is 61 floats (4+16+16+24+1) x2 copies; dead fields should drop so num_slots <= 28.
	testing.expectf(t, m.program.num_slots <= 28, "expected num_slots <= 28 after dead field removal, got %d", m.program.num_slots)

	block := alloc_block(max(m.block_size, 16))
	set_uniform(m, block, "uVal", {1.5, 2.25, 0.5, 3.0})
	oj, oi: [16][4]f32
	run_f32_fixed(m, block, 4, 4, oj[:], nil)
	run_f32_interp_fixed(m, block, 4, 4, oi[:], nil)
	testing.expect(t, slice.equal(slice.reinterpret([]u32, oj[:]), slice.reinterpret([]u32, oi[:])))
	near(t, {oj[0].x, oj[0].y, oj[0].z, oj[0].w}, {2.25 + 3.0 + 12.0, 2.25 + 3.0, 13.5, 1.0})
}

@(test)
test_fragment_stage_inputs_trimming :: proc(t: ^testing.T) {
	vs := `#version 310 es
uniform sampler2D uTex;
out vec4 v_dead0;
out vec2 v_live_uv;
flat out uint v_dead_id;
out vec2 v_deriv;
out vec2 v_tex;
flat out uint v_live_id;
void main() {
	vec3 pos = vec3(float(gl_VertexID), 0.0, 0.0) + textureLod(uTex, vec2(0.0), 0.0).r * 0.0;
	gl_Position = vec4(pos, 1.0);
	v_dead0 = vec4(pos, 1.0);
	v_live_uv = pos.xy * 0.5;
	v_dead_id = 7u;
	v_deriv = pos.xy * 2.0;
	v_tex = pos.xy;
	v_live_id = 3u;
}
`
	fs := `#version 310 es
precision highp float;
struct S {
	vec4 dead0;
	vec2 live_uv;
	uint dead_id;
	vec2 deriv;
	vec2 tex;
	uint live_id;
};
in vec4 v_dead0;
in vec2 v_live_uv;
flat in uint v_dead_id;
in vec2 v_deriv;
in vec2 v_tex;
flat in uint v_live_id;
uniform sampler2D uTex;
layout(location = 0) out vec4 fragColor;
vec4 eval_s(S s) {
	vec2 d = dFdx(s.deriv);
	vec4 tx = texture(uTex, s.tex);
	return vec4(s.live_uv.x + d.x, tx.r, float(s.live_id), 1.0);
}
void main() {
	S s = S(normalize(v_dead0), v_live_uv, v_dead_id + 1u, v_deriv, v_tex, v_live_id);
	fragColor = eval_s(s);
}
`
	// 1. Pipeline compile trims fragment stage_inputs while preserving varying_floats, surviving offsets/locations and vertex outputs.
	p, perrs, pok := compile_pipeline({vertex = vs, fragment = fs})
	defer destroy_pipeline(p)
	testing.expectf(t, pok, "pipeline compile failed: %s", format_errors(perrs, context.temp_allocator))
	if !pok {
		return
	}
	testing.expect_value(t, len(p.vertex.stage_outputs), 6)
	testing.expect_value(t, p.fragment.varying_floats, p.vertex.varying_floats)

	v_offsets: map[string]int
	v_locs: map[string]int
	defer delete(v_offsets)
	defer delete(v_locs)
	for o in p.vertex.stage_outputs {
		v_offsets[o.name] = o.offset
		v_locs[o.name] = o.location
	}
	testing.expect_value(t, len(p.fragment.stage_inputs), 4)
	for fin in p.fragment.stage_inputs {
		testing.expectf(t, fin.name != "v_dead0" && fin.name != "v_dead_id", "dead input %s remained", fin.name)
		testing.expect_value(t, fin.offset, v_offsets[fin.name])
		testing.expect_value(t, fin.location, v_locs[fin.name])
	}

	// 2. Standalone fragment compile() applies the same rule and keeps bound textures & derivatives working.
	mf, ferrs, fok := compile(fs, {profile = .Glsl, stage = .Fragment})
	defer destroy(mf)
	testing.expectf(t, fok, "lone fragment compile failed: %s", format_errors(ferrs, context.temp_allocator))
	if !fok {
		return
	}
	testing.expect_value(t, len(mf.stage_inputs), 4)

	texels := make([][4]f32, 16 * 16, context.temp_allocator)
	for &px, i in texels {
		u := (f32(i % 16) + 0.5) / 16.0
		px = {u * 0.5 + 0.1, 0, 0, 1}
	}
	im := channel_image(texels, 16, 16, .Linear)
	nf := p.fragment.varying_floats
	vals := make([]f32, nf * 4, context.temp_allocator)
	for l in 0 ..< 4 {
		lx := f32(l & 1)
		vals[v_offsets["v_live_uv"] * 4 + l] = 0.25
		vals[v_offsets["v_deriv"] * 4 + l] = lx * 2.0
		vals[v_offsets["v_tex"] * 4 + l] = 0.4
		vals[v_offsets["v_live_id"] * 4 + l] = transmute(f32)u32(5)
	}
	origins := [1][2]i32{{0, 0}}
	shaded_j: [1]Quad_Lanes
	out_j, out_i: [4][4]f32
	t_j := [1][][4]f32{out_j[:]}
	t_i := [1][][4]f32{out_i[:]}
	texs := [1]Channel_Image{im}
	run_fragment_fixed(p.fragment, nil, {count = 1, origin = origins[:], varyings = vals}, t_j[:], shaded_j[:], temp_scratch(), texs[:])
	run_fragment_interp_fixed(p.fragment, nil, {count = 1, origin = origins[:], varyings = vals}, t_i[:], texs[:])
	testing.expect(t, slice.equal(slice.reinterpret([]u32, out_j[:]), slice.reinterpret([]u32, out_i[:])))
	near(t, out_j[0], {0.25 + 2.0, ref_bound_sample(&im, 0.4, 0.5, 0).x, 5.0, 1.0})
}

@(test)
test_dce_semantics_and_hoist_safety :: proc(t: ^testing.T) {
	// 1. Store_Dyn followed by constant-index read must never let hoist_uniform hoist the initial constant read ahead of Store_Dyn.
	fsrc := `#version 310 es
precision highp float;
uniform int uIdx;
layout(location = 0) out vec4 o;
void main() {
	float a[4] = float[4](1.0, 2.0, 3.0, 4.0);
	int k = clamp(int(gl_FragCoord.x) + uIdx, 0, 3);
	a[k] = 10.0;
	vec4 v = vec4(0.0);
	v[k] = 7.0;
	if (int(gl_FragCoord.x) == 3) {
		gl_SampleMask[0] = 5;
		discard;
	}
	o = vec4(a[1], v.y, 1.0, 1.0);
}
`
	mf, ferrs, fok := compile(fsrc, {profile = .Glsl, stage = .Fragment})
	defer destroy(mf)
	testing.expectf(t, fok, "frag compile failed: %s", format_errors(ferrs, context.temp_allocator))
	if fok {
		ublk := alloc_block(max(mf.block_size, 16))
		set_uniform(mf, ublk, "uIdx", {1})
		fp: Fixed_Push
		push, ro := fixed_push(&fp, mf, ublk, nil)
		p_int := mf.program
		p_int.jit_body, p_int.jit_init = nil, nil
		origins := [1][2]i32{{0, 0}}
		shaded_j, shaded_i: [1]Quad_Lanes
		out_j, out_i: [4][4]f32
		sm_j, sm_i: [4]u32
		tj := [1][][4]f32{out_j[:]}
		ti := [1][][4]f32{out_i[:]}
		run_fragment(&mf.program, push, {count = 1, origin = origins[:]}, tj[:], shaded_j[:], temp_scratch(), ro, sm_j[:])
		run_fragment(&p_int, push, {count = 1, origin = origins[:]}, ti[:], shaded_i[:], temp_scratch(), ro, sm_i[:])
		testing.expect_value(t, shaded_j[0], shaded_i[0])
		testing.expect(t, slice.equal(slice.reinterpret([]u32, out_j[:]), slice.reinterpret([]u32, out_i[:])))
		near(t, out_j[0], {10.0, 7.0, 1.0, 1.0})
	}

	// 2. Compute barriers, atomics, shared/buffer/image stores and loop back-edge condition with dead body work.
	csrc := `#version 310 es
layout(local_size_x = 4) in;
shared uint sh[4];
push P {
	uint* v;
	layout(rgba8) writeonly image2D img;
} p;
void main() {
	uint id = gl_LocalInvocationIndex;
	sh[id] = id + 5u;
	barrier();
	float dead_acc = 0.0;
	for (int i = 0; i < 4; i++) {
		dead_acc += float(i) * 1.25;
	}
	uint prev = atomicAdd(p.v[0], sh[id ^ 1u]);
	imageStore(p.img, ivec2(int(id), 0), vec4(float(prev + 1u) / 255.0));
}
`
	mc, cerrs, cok := compile(csrc, {profile = .Glsl, stage = .Compute})
	defer destroy(mc)
	testing.expectf(t, cok, "comp compile failed: %s", format_errors(cerrs, context.temp_allocator))
	if cok {
		buf_j := make([]u32, 4, context.temp_allocator)
		buf_i := make([]u32, 4, context.temp_allocator)
		img_j := make([]u32, 4, context.temp_allocator)
		img_i := make([]u32, 4, context.temp_allocator)
		ptr_j, sp_j := span_of(buf_j)
		ptr_i, sp_i := span_of(buf_i)
		P_Push :: struct {
			v:   u64,
			img: u32,
		}
		push_j := P_Push{v = ptr_j, img = 0}
		push_i := P_Push{v = ptr_i, img = 0}
		run_compute(&mc.program, mem.ptr_to_bytes(&push_j), {1, 1, 1}, temp_scratch(), {
			spans  = {sp_j},
			images = {{data = slice.to_bytes(img_j), width = 4, height = 1, format = .Rgba8}},
		})
		p_c := mc.program
		p_c.jit_body, p_c.jit_init = nil, nil
		run_compute(&p_c, mem.ptr_to_bytes(&push_i), {1, 1, 1}, temp_scratch(), {
			spans  = {sp_i},
			images = {{data = slice.to_bytes(img_i), width = 4, height = 1, format = .Rgba8}},
		})
		testing.expect_value(t, buf_j[0], u32(5 + 6 + 7 + 8))
		testing.expect(t, slice.equal(buf_j, buf_i))
		testing.expect(t, slice.equal(img_j, img_i))
	}
}

@(test)
test_vertex_instance_id_hoisted :: proc(t: ^testing.T) {
	vsrc := `#version 300 es
push P { readonly vec2* pos; } p;
layout(location = 0) out vec2 v_out;
void main() {
	float scale = float(gl_InstanceID) * 0.25 + 1.0;
	v_out = vec2(scale, float(gl_InstanceID + 2));
	vec2 pos = p.pos[gl_VertexID];
	gl_Position = vec4(pos.x * scale, pos.y + float(gl_InstanceID), 0.0, 1.0);
}`
	m, errs, ok := compile(vsrc, {profile = .Glsl, stage = .Vertex})
	defer destroy(m)
	testing.expectf(t, ok, "vertex compile failed: %s", format_errors(errs, context.temp_allocator))
	if !ok {
		return
	}
	testing.expect(t, m.program.init_len > 0, "gl_InstanceID arithmetic should hoist into p.init_len")

	N :: 25 // spans multiple 8-lane/4-lane batches plus a 1-vertex tail batch
	pts: [N][2]f32
	for v in 0 ..< N {
		pts[v] = {f32(v) * 0.5 - 3.0, f32(v) * 0.25 + 1.0}
	}
	ptr, sp := span_of(pts[:])
	sps := [1]Gpu_Span{sp}
	p_int := m.program
	p_int.jit_body, p_int.jit_init = nil, nil
	pos_j := make([][4]f32, N, context.temp_allocator)
	pos_i := make([][4]f32, N, context.temp_allocator)
	vary_j := make([]f32, N * m.varying_floats, context.temp_allocator)
	vary_i := make([]f32, N * m.varying_floats, context.temp_allocator)

	for inst_id in ([?]int{0, 1, 2, 5}) {
		run_vertex(&m.program, mem.ptr_to_bytes(&ptr), N, pos_j, vary_j, temp_scratch(), {instance = inst_id, spans = sps[:]})
		run_vertex(&p_int, mem.ptr_to_bytes(&ptr), N, pos_i, vary_i, temp_scratch(), {instance = inst_id, spans = sps[:]})
		testing.expect(t, slice.equal(pos_j, pos_i), "vertex JIT vs interp position mismatch")
		testing.expect(t, slice.equal(vary_j, vary_i), "vertex JIT vs interp varyings mismatch")
		scale := f32(inst_id) * 0.25 + 1.0
		for v in 0 ..< N {
			testing.expect_value(t, pos_j[v], [4]f32{pts[v].x * scale, pts[v].y + f32(inst_id), 0, 1})
			testing.expect_value(t, vary_j[v * m.varying_floats + 0], scale)
			testing.expect_value(t, vary_j[v * m.varying_floats + 1], f32(inst_id + 2))
		}
	}
}

// Regression test: unreachable functions must never shape reachable outputs
// (uniforms/block_size, inputs_used, channels_used, stage_inputs/varying_floats,
// Shadertoy iChannel scan, image2D param format inference, or channel_pos).
@(test)
test_unreachable_code_no_output_effect :: proc(t: ^testing.T) {
	// 1. Unreachable uniform leaves block_size and uniforms unchanged.
	{
		base_src := `#version 310 es
precision highp float;
uniform float uLive;
layout(location = 0) out vec4 o;
void main() { o = vec4(uLive); }`
		dead_src := `#version 310 es
precision highp float;
uniform float uLive;
uniform vec4 uDead;
vec4 dead_helper() { return uDead; }
layout(location = 0) out vec4 o;
void main() { o = vec4(uLive); }`
		mb, eb, okb := compile(base_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(mb)
		md, ed, okd := compile(dead_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(md)
		testing.expectf(t, okb && okd, "uniforms compile failed: %s / %s", format_errors(eb, context.temp_allocator), format_errors(ed, context.temp_allocator))
		testing.expect_value(t, md.block_size, mb.block_size)
		testing.expect_value(t, len(md.uniforms), len(mb.uniforms))
		_, has_dead := find_uniform(md, "uDead")
		testing.expect(t, !has_dead, "unreachable uDead must not appear in uniforms")
	}

	// 2. Unreachable Shadertoy builtins do not pollute inputs_used or output shaders.
	{
		base_src := `void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(fragCoord, 0.0, 1.0); }`
		dead_src := `void dead_time(out vec4 d) { d = vec4(iTime, iMouse.xy, float(iFrame)); }
void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(fragCoord, 0.0, 1.0); }`
		mb, eb, okb := compile(base_src, {profile = .Shadertoy})
		defer destroy(mb)
		md, ed, okd := compile(dead_src, {profile = .Shadertoy})
		defer destroy(md)
		testing.expectf(t, okb && okd, "builtins compile failed: %s / %s", format_errors(eb, context.temp_allocator), format_errors(ed, context.temp_allocator))
		testing.expect_value(t, md.inputs_used, mb.inputs_used)
		testing.expect(t, slice.equal(md.spirv, mb.spirv), "unreachable builtin changed spirv")
		testing.expect_value(t, md.msl, mb.msl)
	}

	// 3. Unreachable sampler2D use does not leak into inputs_used or compiled shaders.
	{
		base_src := `#version 310 es
precision highp float;
uniform sampler2D sDead;
uniform sampler2D sLive;
layout(location = 0) out vec4 o;
void main() { o = texture(sLive, vec2(0.5)); }`
		dead_src := `#version 310 es
precision highp float;
uniform sampler2D sDead;
uniform sampler2D sLive;
vec4 dead_sample(vec2 uv) { return texture(sDead, uv); }
layout(location = 0) out vec4 o;
void main() { o = texture(sLive, vec2(0.5)); }`
		mb, eb, okb := compile(base_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(mb)
		md, ed, okd := compile(dead_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(md)
		testing.expectf(t, okb && okd, "samplers compile failed: %s / %s", format_errors(eb, context.temp_allocator), format_errors(ed, context.temp_allocator))
		testing.expect_value(t, md.inputs_used, mb.inputs_used)
		testing.expect(t, .Channel0 not_in md.inputs_used && .Channel1 in md.inputs_used, "expected only reachable sLive (channel 1) in inputs_used")
		testing.expect_value(t, md.channels_used, mb.channels_used)
		testing.expect_value(t, md.num_samplers, mb.num_samplers)
		testing.expect_value(t, md.channel_pos[0], mb.channel_pos[0])
		testing.expect(t, slice.equal(md.spirv, mb.spirv), "unreachable sampler use changed spirv")
		testing.expect_value(t, md.msl, mb.msl)
	}

	// 4. Unreachable stage input does not allocate varying rows or appear in stage_inputs.
	{
		dead_src := `#version 310 es
precision highp float;
in vec4 vDead;
in vec2 vLive;
vec4 dead_v() { return vDead; }
layout(location = 0) out vec4 o;
void main() { o = vec4(vLive, 0.0, 1.0); }`
		m, errs, ok := compile(dead_src, {profile = .Glsl, stage = .Fragment})
		defer destroy(m)
		testing.expectf(t, ok, "stage input compile failed: %s", format_errors(errs, context.temp_allocator))
		testing.expect_value(t, len(m.stage_inputs), 1)
		if len(m.stage_inputs) == 1 {
			testing.expect_value(t, m.stage_inputs[0].name, "vLive")
		}
		testing.expect_value(t, m.varying_floats, 2)
	}

	// 5. Unreachable Shadertoy iChannel0 does not populate channels_used or num_samplers.
	{
		dead_src := `vec4 dead_st(vec2 uv) { return texture(iChannel0, uv); }
void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(1.0); }`
		m, errs, ok := compile(dead_src, {profile = .Shadertoy})
		defer destroy(m)
		testing.expectf(t, ok, "shadertoy iChannel0 compile failed: %s", format_errors(errs, context.temp_allocator))
		testing.expect_value(t, m.channels_used, bit_set[0 ..< SAMPLER_COUNT]{})
		testing.expect_value(t, m.num_samplers, 0)
	}

	// 6. Unreachable call with conflicting image2D format does not break infer_image_param_formats.
	{
		dead_src := `#version 310 es
layout(local_size_x = 1) in;
push P { layout(rgba8) image2D im8; layout(rgba16f) image2D im16; } p;
vec4 helper(image2D im) { return imageLoad(im, ivec2(0)); }
vec4 dead_caller() { return helper(p.im16); }
void main() { imageStore(p.im8, ivec2(0), helper(p.im8)); }`
		m, errs, ok := compile(dead_src, {profile = .Glsl, stage = .Compute})
		defer destroy(m)
		testing.expectf(t, ok, "image param infer compile failed: %s", format_errors(errs, context.temp_allocator))
	}

	// 7. Unreachable earlier iChannel0/textureSize use does not override reachable channel_pos.
	{
		dead_src := `vec4 dead_early(vec2 uv) { return texture(iChannel0, uv); }
ivec2 dead_size() { return textureSize(iChannel3, 0); }
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 sz = textureSize(iChannel3, 0);
    fragColor = texture(iChannel0, fragCoord * 0.1) + texelFetch(iChannel3, sz, 0) * 0.0;
}`
		m, errs, ok := compile(dead_src, {profile = .Shadertoy})
		defer destroy(m)
		testing.expectf(t, ok, "channel_pos compile failed: %s", format_errors(errs, context.temp_allocator))
		testing.expect_value(t, m.channel_pos[0].line, 5)
		testing.expect_value(t, m.channel_pos[3].line, 4)
	}
}

// Bound texelFetch range rules: int and uint lod (negative int and huge uint
// are out of range), signed x/y/layer bounds per level max(w >> l, 1) x max(h >> l, 1),
// truncated mip chains, non-square images, 2D arrays, and Shadertoy flip_y in both engines.
@(test)
test_texel_fetch_range :: proc(t: ^testing.T) {
	make_fetch_img :: proc(w, h, layers, levels, ch: int) -> Channel_Image {
		fill :: proc(lw, lh, layers, l, ch: int) -> []f32 {
			px := make([]f32, lw * lh * layers * 4, context.temp_allocator)
			for z in 0 ..< layers {
				for y in 0 ..< lh {
					for x in 0 ..< lw {
						idx := ((z * lh + y) * lw + x) * 4
						px[idx + 0] = (f32(x) + 0.5) / f32(lw)
						px[idx + 1] = (f32(y) + 0.5) / f32(lh)
						px[idx + 2] = f32(l)
						px[idx + 3] = (f32(z) if layers > 1 || ch > 0 else 0) + f32(ch) * 100
					}
				}
			}
			return px
		}
		n_lv := levels if levels > 0 else channel_level_count(w, h)
		im := Channel_Image{
			format     = .F32,
			data       = fill(w, h, layers, 0, ch),
			width      = w,
			height     = h,
			components = 4,
			layers     = layers,
		}
		if n_lv > 1 {
			mips := make([]Channel_Level, n_lv - 1, context.temp_allocator)
			for l in 1 ..< n_lv {
				lw, lh := max(w >> uint(l), 1), max(h >> uint(l), 1)
				mips[l - 1] = {
					texels = slice.to_bytes(fill(lw, lh, layers, l, ch)),
					width  = lw,
					height = lh,
				}
			}
			im.levels = mips
		}
		return im
	}
	ref :: proc(size: [3]i32, levels: i32, x, y, z: i32, l: u32, ch: int, arr, flip: bool) -> [4]f32 {
		w, h := i64(size.x), i64(size.y)
		if l >= 63 || max(w, h) >> l == 0 || (levels > 0 && l >= u32(levels)) {
			return {}
		}
		lw, lh := max(w >> l, 1), max(h >> l, 1)
		if x < 0 || y < 0 || i64(x) >= lw || i64(y) >= lh || (arr && (z < 0 || z >= size.z)) {
			return {}
		}
		fy := i32(lh) - 1 - y if flip else y
		return {(f32(x) + 0.5) / f32(lw), (f32(fy) + 0.5) / f32(lh), f32(l), (f32(z) if arr else 0) + f32(ch) * 100}
	}
	FRAG :: `#version 310 es
precision highp float;
precision highp int;
push P {
    readonly ivec4* q;
    texture2D s;
    texture2DArray a;
} p;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
void main() {
    ivec4 c = p.q[int(gl_FragCoord.y) * 64 + int(gl_FragCoord.x)];
    o0 = texelFetch(p.s, c.xy, c.z);
    o1 = texelFetch(p.s, c.xy, uint(c.z));
    o2 = texelFetch(p.a, c.xyw, c.z);
}`
	COMP :: `#version 310 es
layout(local_size_x = 64) in;
push P {
    readonly ivec4* q;
    writeonly vec4* o;
    texture2D s;
    texture2DArray a;
} p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    ivec4 c = p.q[i];
    p.o[i * 3u] = texelFetch(p.s, c.xy, c.z);
    p.o[i * 3u + 1u] = texelFetch(p.s, c.xy, uint(c.z));
    p.o[i * 3u + 2u] = texelFetch(p.a, c.xyw, c.z);
}`
	fm, ferrs, fok := compile(FRAG, {profile = .Glsl, stage = .Fragment})
	defer destroy(fm)
	cm, cerrs, cok := compile(COMP, {profile = .Glsl, stage = .Compute})
	defer destroy(cm)
	if !testing.expectf(t, fok && cok, "%s%s", format_errors(ferrs, context.temp_allocator), format_errors(cerrs, context.temp_allocator)) {
		return
	}
	Case :: struct {
		size:   [3]i32,
		levels: i32,
	}
	cases := [?]Case{{{13, 6, 3}, 0}, {{6, 13, 1}, 0}, {{1, 1, 2}, 0}, {{64, 64, 3}, 0}, {{64, 64, 3}, 1}, {{64, 64, 3}, 3}, {{13, 6, 3}, 2}}
	Frag_Push :: struct { q: u64, s, a: u32 }
	Comp_Push :: struct { q, o: u64, s, a: u32 }
	for cs in cases {
		size := cs.size
		qs := make([dynamic][4]i32, context.temp_allocator)
		LODS :: [?]i32{-1, 0, 1, 2, 3, 4, 5, 6, 7, 31, 32, min(i32)}
		for l in LODS {
			lw, lh := max(size.x >> u32(l), 1), max(size.y >> u32(l), 1)
			xs := [7]i32{min(i32), -1, 0, 1, lw - 1, lw, max(i32)}
			ys := [7]i32{min(i32), -1, 0, 1, lh - 1, lh, max(i32)}
			for y in ys {
				for x in xs {
					for z in ([4]i32{-1, 0, size.z - 1, size.z}) {
						append(&qs, [4]i32{x, y, l, z})
					}
				}
			}
		}
		for len(qs) % 128 != 0 {
			append(&qs, [4]i32{})
		}
		n := len(qs)
		qptr, qsp := span_of(qs[:])
		im2 := make_fetch_img(int(size.x), int(size.y), 1, int(cs.levels), 0)
		ima := make_fetch_img(int(size.x), int(size.y), int(size.z), int(cs.levels), 1)
		texs := [2]Channel_Image{im2, ima}
		wants := make([][3][4]f32, n, context.temp_allocator)
		for q, i in qs {
			for k in 0 ..< 3 {
				wants[i][k] = ref(size, cs.levels, q.x, q.y, q.w, u32(q.z), 1 if k == 2 else 0, k == 2, false)
			}
		}
		for interp in ([2]bool{false, true}) {
			tg := [3][][4]f32{make([][4]f32, n, context.temp_allocator), make([][4]f32, n, context.temp_allocator), make([][4]f32, n, context.temp_allocator)}
			fpush := Frag_Push{q = qptr, s = 0, a = 1}
			fopts := Run_Options{spans = {qsp}, textures = texs[:], samplers = OPLAT_SAMPLERS[:]}
			if interp {
				run_targets_interp(&fm.program, mem.ptr_to_bytes(&fpush), 64, n / 64, tg[:], temp_scratch(), fopts)
			} else {
				run_targets(&fm.program, mem.ptr_to_bytes(&fpush), 64, n / 64, tg[:], temp_scratch(), fopts)
			}
			bad := 0
			for i in 0 ..< n {
				for k in 0 ..< 3 {
					if transmute([4]u32)tg[k][i] != transmute([4]u32)wants[i][k] {
						if bad < 4 {
							testing.expectf(t, false, "fragment %v interp=%v query %v output %d: %v, want %v", cs, interp, qs[i], k, tg[k][i], wants[i][k])
						}
						bad += 1
					}
				}
			}
			testing.expectf(t, bad == 0, "fragment %v interp=%v: %d mismatches", cs, interp, bad)

			ow := make([]u32, n * 12, context.temp_allocator)
			optr, osp := span_of(ow)
			cpush := Comp_Push{q = qptr, o = optr, s = 0, a = 1}
			csps := [2]Gpu_Span{qsp, osp}
			copts := Run_Options{spans = csps[:], textures = texs[:], samplers = OPLAT_SAMPLERS[:]}
			if interp {
				cjit_interp(&cm.program, mem.ptr_to_bytes(&cpush), {n / 64, 1, 1}, copts)
			} else {
				run_compute(&cm.program, mem.ptr_to_bytes(&cpush), {n / 64, 1, 1}, temp_scratch(), copts)
			}
			cw := slice.reinterpret([][3][4]u32, ow)
			bad = 0
			for i in 0 ..< n {
				if cw[i] != transmute([3][4]u32)wants[i] {
					if bad < 4 {
						testing.expectf(t, false, "compute %v interp=%v query %v: %v, want %v", cs, interp, qs[i], transmute([3][4]f32)cw[i], wants[i])
					}
					bad += 1
				}
			}
			testing.expectf(t, bad == 0, "compute %v interp=%v: %d mismatches", cs, interp, bad)
		}
	}

	// Shadertoy: p.y from the level's bottom row, through a sampler parameter.
	ST :: `vec4 fetch(sampler2D s, ivec2 p, int l) { return texelFetch(s, p, l); }
void mainImage(out vec4 c, in vec2 f) {
    ivec2 p = ivec2(f) - 2;
    int l = int(f.x) % 3 + int(f.y) % 2 * 3 - 1;
    vec4 t = fetch(iChannel1, p, l);
    c = vec4(t.xy, t.z * 0.125, 1.0);
}`
	sm, serrs, sok := compile(ST, {profile = .Shadertoy})
	defer destroy(sm)
	if !testing.expectf(t, sok, "%s", format_errors(serrs, context.temp_allocator)) {
		return
	}
	W, H :: 18, 10
	block := alloc_block(sm.block_size)
	write_builtins(block, {resolution = {W, H, 1}, channel_resolution = {1 = {3, 2, 1}}})
	st_im := make_fetch_img(13, 6, 1, 0, 1)
	st_texs := [2]Channel_Image{{}, st_im}
	want := make([][4]f32, W * H, context.temp_allocator)
	for y in 0 ..< H {
		for x in 0 ..< W {
			fy := H - 1 - y
			r := ref({13, 6, 1}, 0, i32(x - 2), i32(fy - 2), 0, u32(i32(x % 3 + fy % 2 * 3 - 1)), 1, false, true)
			want[y * W + x] = {r.x, r.y, r.z * 0.125, 1}
		}
	}
	for interp in ([2]bool{false, true}) {
		out := make([][4]f32, W * H, context.temp_allocator)
		if interp {
			run_f32_interp_fixed(sm, block, W, H, out, st_texs[:])
		} else {
			run_f32_fixed(sm, block, W, H, out, st_texs[:])
		}
		testing.expectf(t, slice.equal(slice.reinterpret([]u32, out), slice.reinterpret([]u32, want)), "Shadertoy interp=%v mismatch", interp)
	}
}

// Bound texelFetch under a branch running some lanes of a quad: helper lanes
// still fetch so dFdx of the fetched result reads the neighbour's texel across
// every 4-lane mask on an odd-sized 17x9 layer at levels 0 and 1.
@(test)
test_texel_fetch_helper_lanes :: proc(t: ^testing.T) {
	W, H :: 17, 9
	fill :: proc(lw, lh, l: int) -> []f32 {
		px := make([]f32, lw * lh * 4, context.temp_allocator)
		for y in 0 ..< lh {
			for x in 0 ..< lw {
				i := (y * lw + x) * 4
				px[i + 0] = (f32(x) + 0.5) / f32(lw)
				px[i + 1] = (f32(y) + 0.5) / f32(lh)
				px[i + 2] = f32(l) + 0.25
				px[i + 3] = 1
			}
		}
		return px
	}
	lw1, lh1 := max(W >> 1, 1), max(H >> 1, 1)
	lvs := [1]Channel_Level{{texels = slice.to_bytes(fill(lw1, lh1, 1)), width = lw1, height = lh1}}
	im := Channel_Image{format = .F32, data = fill(W, H, 0), width = W, height = H, components = 4, levels = lvs[:]}
	fetch :: proc(x, y, l: i32) -> [4]f32 {
		lw, lh := max(i32(W) >> u32(l), 1), max(i32(H) >> u32(l), 1)
		if x < 0 || y < 0 || x >= lw || y >= lh {
			return {}
		}
		return {(f32(x) + 0.5) / f32(lw), (f32(y) + 0.5) / f32(lh), f32(l) + 0.25, 1}
	}
	FRAG :: `#version 310 es
precision highp float;
precision highp int;
uniform sampler2D s;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int q = (p.x >> 1) + (p.y >> 1) * 9;
    int lane = (p.x & 1) | ((p.y & 1) << 1);
    vec4 t = vec4(-1.0);
    vec4 d = vec4(-2.0);
    if ((((q & 15) >> lane) & 1) != 0) {
        vec4 f = texelFetch(s, p - ivec2(1, 0), (p.y >> 2) % 2);
        t = f;
        d = dFdx(f);
    }
    o0 = t;
    o1 = d;
}`
	fm, ferrs, fok := compile(FRAG, {profile = .Glsl, stage = .Fragment})
	defer destroy(fm)
	if !testing.expectf(t, fok, "%s", format_errors(ferrs, context.temp_allocator)) {
		return
	}
	want0 := make([][4]f32, W * H, context.temp_allocator)
	want1 := make([][4]f32, W * H, context.temp_allocator)
	for y in 0 ..< i32(H) {
		for x in 0 ..< i32(W) {
			bits := ((x >> 1) + (y >> 1) * 9) & 15
			l := (y >> 2) % 2
			i := y * W + x
			want0[i], want1[i] = -1, -2
			if (bits >> u32((x & 1) | (y & 1) << 1)) & 1 != 0 {
				want0[i] = fetch(x - 1, y, l)
				a := fetch(x &~ 1 - 1, y, l)
				b := fetch(x | 1 - 1, y, l)
				want1[i] = b - a
			}
		}
	}
	texs := [1]Channel_Image{im}
	for interp in ([2]bool{false, true}) {
		tg := [2][][4]f32{make([][4]f32, W * H, context.temp_allocator), make([][4]f32, W * H, context.temp_allocator)}
		if interp {
			run_targets_interp_fixed(fm, nil, W, H, tg[:], texs[:])
		} else {
			run_targets_fixed(fm, nil, W, H, tg[:], texs[:])
		}
		bad := 0
		for i in 0 ..< W * H {
			if transmute([4]u32)tg[0][i] != transmute([4]u32)want0[i] || transmute([4]u32)tg[1][i] != transmute([4]u32)want1[i] {
				if bad < 4 {
					testing.expectf(t, false, "fragment interp=%v (%d, %d): %v %v, want %v %v", interp, i % W, i / W, tg[0][i], tg[1][i], want0[i], want1[i])
				}
				bad += 1
			}
		}
		testing.expectf(t, bad == 0, "fragment interp=%v: %d mismatches", interp, bad)
	}
}

@(test)
test_msl_prelude_helpers :: proc(t: ^testing.T) {
	PRE :: `#version 310 es
precision highp float;
uniform float uS;
uniform vec2 uV2;
uniform vec3 uV3;
uniform mat2 uM2;
uniform mat2 uM2b;
uniform mat3 uM3;
uniform mat4 uM4;
layout(location = 0) out vec4 o;
`
	SIGNATURES :: [15]string {
		"oksl_mod(",
		"oksl_comp_mult(",
		"oksl_comp_div(",
		"oksl_add_s(",
		"oksl_sub_s(",
		"oksl_s_sub(",
		"oksl_div_s(",
		"oksl_s_div(",
		"oksl_meq(",
		"oksl_outer(",
		"oksl_diag(",
		"oksl_resize(",
		"oksl_inverse(float2x2",
		"oksl_inverse(float3x3",
		"oksl_inverse(float4x4",
	}

	// Minimal shader: header only, no prelude helpers.
	{
		m, errs, ok := compile(strings.concatenate({PRE, "void main() { o = vec4(uS); }"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment, no_spirv = true, no_cpu = true})
		defer destroy(m)
		testing.expectf(t, ok, "minimal failed: %s", format_errors(errs, context.temp_allocator))
		testing.expect(t, strings.contains(m.msl, "#include <metal_stdlib>\nusing namespace metal;\n\n"), "missing MSL header")
		for sig in SIGNATURES {
			testing.expectf(t, !strings.contains(m.msl, sig), "minimal shader should omit %s", sig)
		}
	}

	// Each helper present only when called; also test s+m, !=, and compound ops.
	Case :: struct {
		idx:  int,
		body: string,
	}
	cases := [?]Case {
		{0, "void main() { o = vec4(mod(uS, 2.0)); }"},
		{1, "void main() { o = vec4(matrixCompMult(uM2, uM2b)[0][0]); }"},
		{2, "void main() { o = vec4((uM2 / uM2b)[0][0]); }"},
		{2, "void main() { mat2 m = uM2; m /= uM2b; o = vec4(m[0][0]); }"},
		{3, "void main() { o = vec4((uM2 + uS)[0][0]); }"},
		{3, "void main() { o = vec4((uS + uM2)[0][0]); }"},
		{3, "void main() { mat2 m = uM2; m += uS; o = vec4(m[0][0]); }"},
		{4, "void main() { o = vec4((uM2 - uS)[0][0]); }"},
		{5, "void main() { o = vec4((uS - uM2)[0][0]); }"},
		{6, "void main() { o = vec4((uM2 / uS)[0][0]); }"},
		{7, "void main() { o = vec4((uS / uM2)[0][0]); }"},
		{8, "void main() { o = vec4(uM2 == uM2b ? 1.0 : 0.0); }"},
		{8, "void main() { o = vec4(uM2 != uM2b ? 1.0 : 0.0); }"},
		{9, "void main() { o = vec4(outerProduct(uV2, uV3)[0][0]); }"},
		{10, "void main() { o = vec4(mat2(uS)[0][0]); }"},
		{11, "void main() { o = vec4(mat3(uM2)[0][0]); }"},
		{12, "void main() { o = vec4(inverse(uM2)[0][0]); }"},
		{13, "void main() { o = vec4(inverse(uM3)[0][0]); }"},
		{14, "void main() { o = vec4(inverse(uM4)[0][0]); }"},
	}
	sigs := SIGNATURES
	for c in cases {
		m, errs, ok := compile(strings.concatenate({PRE, c.body}, context.temp_allocator), {profile = .Glsl, stage = .Fragment, no_spirv = true, no_cpu = true})
		defer destroy(m)
		if !testing.expectf(t, ok, "case %s failed: %s", sigs[c.idx], format_errors(errs, context.temp_allocator)) {
			continue
		}
		for s, si in sigs {
			has := strings.contains(m.msl, s)
			testing.expectf(t, has == (si == c.idx), "case %s (%s): contains %s = %v", sigs[c.idx], c.body, s, has)
		}
		testing.expectf(t, strings.contains(m.msl, "__attribute__((always_inline)) inline "), "case %s missing always_inline on helper", sigs[c.idx])
	}

	// Unreachable helper calls must emit nothing and leave output byte-identical.
	DEAD_FN :: `
float dead_all() {
	float a = mod(uS, 2.0);
	mat2 b = matrixCompMult(uM2, uM2b) / (uM2 + uS) - (uS - uM2) / uS + (uS / uM2) + (uM2 - uS);
	mat3 c = mat3(b) + mat3(outerProduct(uV2, uV3));
	float d = (b == uM2 ? 1.0 : 0.0) + mat2(uS)[0][0] + inverse(uM2)[0][0] + inverse(c)[0][0] + inverse(uM4)[0][0];
	return a + d;
}
`
	{
		mb, eb, okb := compile(strings.concatenate({PRE, "void main() { o = vec4(uS); }"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment})
		defer destroy(mb)
		md, ed, okd := compile(strings.concatenate({PRE, DEAD_FN, "void main() { o = vec4(uS); }"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment})
		defer destroy(md)
		testing.expectf(t, okb && okd, "unreachable empty failed: %s / %s", format_errors(eb, context.temp_allocator), format_errors(ed, context.temp_allocator))
		testing.expect(t, slice.equal(md.spirv, mb.spirv), "unreachable prelude calls changed spirv")
		testing.expect_value(t, md.msl, mb.msl)
	}
	{
		mb, eb, okb := compile(strings.concatenate({PRE, "void main() { o = vec4(mod(uS, 2.0)); }"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment})
		defer destroy(mb)
		md, ed, okd := compile(strings.concatenate({PRE, "float dead_inv() { return inverse(uM4)[0][0]; }\nvoid main() { o = vec4(mod(uS, 2.0)); }"}, context.temp_allocator), {profile = .Glsl, stage = .Fragment})
		defer destroy(md)
		testing.expectf(t, okb && okd, "unreachable mod+inv failed: %s / %s", format_errors(eb, context.temp_allocator), format_errors(ed, context.temp_allocator))
		testing.expect(t, slice.equal(md.spirv, mb.spirv), "unreachable inverse changed spirv")
		testing.expect_value(t, md.msl, mb.msl)
		testing.expect(t, strings.contains(md.msl, "oksl_mod(") && !strings.contains(md.msl, "oksl_inverse("), "expected only oksl_mod")
	}
}
