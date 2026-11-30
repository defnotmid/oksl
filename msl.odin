package oksl

import "core:fmt"
import "core:strings"

// Metal Shading Language emission for SDL_GPU on macOS. The fragment entry
// MSL_ENTRY declares what Checked.interface lists: stage inputs at location
// N as [[user(locnN)]] (layer.vert writes uv as locn0), gl_FragCoord
// as [[position]], outputs as [[color(N)]] of the returned Oksl_Out, the
// uniform block at [[buffer(0)]] and channel n at [[texture(n)]] /
// [[sampler(n)]]. User names get an `ok_` prefix so they never collide with
// Metal names; globals (and the stage variables, in_* and out_*) live in a
// struct passed to every function together with the uniforms and channels.

@(private)
Msl :: struct {
	u:       ^Unit,
	c:       ^Checked,
	b:       strings.Builder,
	helpers: strings.Builder,
	// The current function's temporaries, declared ahead of its body.
	fn_vars: strings.Builder,
	// Constructors that need a helper function, by signature.
	ctor_helpers: map[string]string,
	indent:  int,
	temp_id: int,
	// Extra parameters/arguments every user function takes.
	params:  string,
	args:    string,
	// The sampler2DArray helpers written to `helpers`.
	array_helpers: bit_set[Builtin],
	// texelFetch's helpers written to `helpers` (msl_fetch_helper).
	fetch_helpers: bit_set[Msl_Fetch],
	sh_words:      int,
	sh_off:        []int,
	has_cas:       bool,
	// oksl_powi, pow(x, n)'s helper for a literal whole n (pow_int_exponent), written to `helpers`.
	has_powi:      bool,
	// Layout.Oplat terminating discard tracking (`g._discarded`).
	may_discard:   []bool,
	has_discard:   bool,
	uses_tables:   bool,
	uses_samplers: bool,
	cur_ret:       Type,
	in_entry:      bool,
}

// A sampler's Metal texture type.
@(private)
msl_texture_type :: proc "contextless" (t: Type) -> string {
	return "texture2d_array<float>" if t == T_SAMPLER_ARRAY else "texture2d<float>"
}

// A storage image's Metal texture type.
@(private)
msl_image_type :: proc(t: Type) -> string {
	acc := "access::read" if image_readonly(t) else ("access::write" if image_writeonly(t) else "access::read_write")
	return fmt.aprintf("texture2d<%s, %s>", msl_scalar(image_texel_base(t)), acc)
}

// texelFetch's helpers: a sampler2D's, one counting p.y from the level's
// bottom row (Shadertoy's), a sampler2DArray's.
@(private)
Msl_Fetch :: enum u8 {
	Plain,
	Flip,
	Array,
}

// texelFetch as a helper taking the texture, p and the lod as a uint (a
// negative int one out of range as a huge uint): read() of texel p (its
// layer p.z) at level l, (0, 0, 0, 0) outside the level, the levels or the
// layers, whatever the sampler. Metal leaves read() and the size queries
// undefined out of range, so the level is checked before its size is
// queried, and the texel before it is read.
@(private)
msl_fetch_helper :: proc(m: ^Msl, k: Msl_Fetch) -> string {
	@(rodata, static)
	names := [Msl_Fetch]string{.Plain = "oksl_fetch", .Flip = "oksl_fetch_flip", .Array = "oksl_fetch_array"}
	if k not_in m.fetch_helpers {
		m.fetch_helpers += {k}
		switch k {
		case .Plain:
			strings.write_string(&m.helpers, "inline float4 oksl_fetch(texture2d<float> t, int2 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint2 q = uint2(p);\n\treturn q.x < t.get_width(l) && q.y < t.get_height(l) ? t.read(q, l) : float4(0.0f);\n}\n")
		case .Flip:
			strings.write_string(&m.helpers, "inline float4 oksl_fetch_flip(texture2d<float> t, int2 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint h = t.get_height(l);\n\tuint2 q = uint2(uint(p.x), h - 1u - uint(p.y));\n\treturn q.x < t.get_width(l) && q.y < h ? t.read(q, l) : float4(0.0f);\n}\n")
		case .Array:
			strings.write_string(&m.helpers, "inline float4 oksl_fetch_array(texture2d_array<float> t, int3 p, uint l) {\n\tif (l >= t.get_num_mip_levels()) return float4(0.0f);\n\tuint3 q = uint3(p);\n\treturn q.x < t.get_width(l) && q.y < t.get_height(l) && q.z < t.get_array_size() ? t.read(q.xy, q.z, l) : float4(0.0f);\n}\n")
		}
	}
	return names[k]
}

// A sampler2DArray sample (b: Texture_Lod, Texture or Texture_Grad) as a
// helper taking the coordinate once: Metal takes the layer apart, as a
// uint, which GPUs otherwise round to nearest even and clamp.
@(private)
msl_array_helper :: proc(m: ^Msl, b: Builtin) -> string {
	if b not_in m.array_helpers {
		if m.array_helpers == {} {
			strings.write_string(&m.helpers, "inline uint oksl_layer(texture2d_array<float> t, float z) { return uint(clamp(rint(z), 0.0f, float(t.get_array_size()) - 1.0f)); }\n")
		}
		m.array_helpers += {b}
		#partial switch b {
		case .Texture_Lod:
			strings.write_string(&m.helpers, "inline float4 oksl_sample_level(texture2d_array<float> t, sampler s, float3 c, float l) { return t.sample(s, c.xy, oksl_layer(t, c.z), level(l)); }\n")
		case .Texture:
			strings.write_string(&m.helpers, "inline float4 oksl_sample_bias(texture2d_array<float> t, sampler s, float3 c, float b) { return t.sample(s, c.xy, oksl_layer(t, c.z), bias(b)); }\n")
		case .Texture_Grad:
			strings.write_string(&m.helpers, "inline float4 oksl_sample_grad(texture2d_array<float> t, sampler s, float3 c, float2 dx, float2 dy) { return t.sample(s, c.xy, oksl_layer(t, c.z), gradient2d(dx, dy)); }\n")
		}
	}
	#partial switch b {
	case .Texture_Lod:
		return "oksl_sample_level"
	case .Texture:
		return "oksl_sample_bias"
	}
	return "oksl_sample_grad"
}

emit_msl :: proc(u: ^Unit, c: ^Checked) -> string {
	has_oplat_images := false
	if u.layout == .Oplat {
		for sid in c.push.fields {
			if u.syms[sid].storage == .Push_Image {
				has_oplat_images = true
				break
			}
		}
	}
	uses_tables := u.layout == .Oplat && (len(c.oplat_channels) > 0 || has_oplat_images)
	uses_samplers := false
	if uses_tables {
		for ch in c.oplat_channels {
			if ch.smp.offset >= 0 {
				uses_samplers = true
				break
			}
		}
	}
	m := Msl {
		u             = u,
		c             = c,
		b             = strings.builder_make(),
		helpers       = strings.builder_make(),
		fn_vars       = strings.builder_make(),
		ctor_helpers  = make(map[string]string),
		uses_tables   = uses_tables,
		uses_samplers = uses_samplers,
	}
	// Shared parameters: uniforms, globals and the channels in use.
	pb := strings.builder_make()
	ab := strings.builder_make()
	// Without a uniform block (a GLSL shader using no uniforms) there is no
	// `u` to pass.
	has_block := false
	has_push := c.push.present
	for row in c.interface {
		has_block ||= row.kind == .Uniform_Block
	}
	if has_push {
		fmt.sbprintf(&pb, "constant ok_%s& u, thread Oksl_Globals& g", c.push.name)
		strings.write_string(&ab, "u, g")
	} else {
		strings.write_string(&pb, "constant Oksl_Uniforms& u, thread Oksl_Globals& g" if has_block else "thread Oksl_Globals& g")
		strings.write_string(&ab, "u, g" if has_block else "g")
	}
	if m.uses_tables {
		strings.write_string(&pb, ", constant Tables& tables")
		strings.write_string(&ab, ", tables")
	}
	if m.uses_samplers {
		strings.write_string(&pb, ", constant Smp* oksl_smp")
		strings.write_string(&ab, ", oksl_smp")
	}
	for row in c.interface {
		#partial switch row.kind {
		case .Channel:
			n := u.syms[row.sym].name
			fmt.sbprintf(&pb, ", %s ok_%s_tex, sampler ok_%s_smp", msl_texture_type(sym_type(u, row.sym)), n, n)
			fmt.sbprintf(&ab, ", ok_%s_tex, ok_%s_smp", n, n)
		case .Storage_Image:
			n := u.syms[row.sym].name
			fmt.sbprintf(&pb, ", %s ok_%s_img", msl_image_type(sym_type(u, row.sym)), n)
			fmt.sbprintf(&ab, ", ok_%s_img", n)
		case .Buffer:
			sym := u.syms[row.sym]
			bd := u.buffer_decls[c.buffer_decls[sym.index]]
			qual := "const device uint*" if bd.readonly else "device uint*"
			fmt.sbprintf(&pb, ", %s oksl_buf_%s", qual, sym.name)
			fmt.sbprintf(&ab, ", oksl_buf_%s", sym.name)
		}
	}
	if len(c.shared_vars) > 0 {
		m.sh_off = make([]int, len(u.syms))
		for sh in c.shared_vars {
			m.sh_off[sh] = m.sh_words
			m.sh_words += component_count(u, sym_type(u, sh))
		}
		if m.sh_words > 0 {
			strings.write_string(&pb, ", threadgroup uint* oksl_sh")
			strings.write_string(&ab, ", oksl_sh")
		}
	}
	m.params = strings.to_string(pb)
	m.args = strings.to_string(ab)
	if len(c.images) > 0 || has_oplat_images {
		strings.write_string(&m.helpers, "template<typename T> inline void oksl_fence(texture2d<T, access::read_write> t) { t.fence(); }\n")
		strings.write_string(&m.helpers, "template<typename T> inline void oksl_fence(texture2d<T, access::write> t) {}\n")
	}
	if u.layout == .Oplat {
		m.may_discard = make([]bool, len(u.funcs), context.temp_allocator)
		for f in c.funcs {
			body_id := u.func_decls[u.funcs[f].decl].body
			if body_id != 0 && stmt_may_discard(u, m.may_discard, body_id) {
				m.may_discard[f] = true
			}
		}
		m.has_discard = c.entry != 0 && m.may_discard[c.entry]
	}

	body := strings.builder_make()
	m.b = body
	if !has_push {
		for t in u.structs {
			w(&m, "struct ok_%s {{\n", t.name)
			for f in u.fields[t.fields.start:][:t.fields.count] {
				w(&m, "\t%s ok_%s;\n", msl_type(&m, ty(u, f.type)), f.name)
			}
			w(&m, "};\n\n")
		}
	}
	w(&m, "struct Oksl_Globals {{\n")
	if u.layout == .Oplat && m.has_discard {
		w(&m, "\tbool _discarded;\n")
	}
	for g in c.globals {
		w(&m, "\t%s ok_%s;\n", msl_type(&m, sym_type(u, g)), u.syms[g].name)
	}
	for row in c.interface {
		#partial switch row.kind {
		case .Stage_In, .Frag_Coord, .Front_Facing, .Vertex_ID, .Instance_ID,
		     .Global_Invocation_ID, .Local_Invocation_ID, .Work_Group_ID, .Num_Work_Groups, .Local_Invocation_Index:
			w(&m, "\t%s in_%s;\n", msl_type(&m, sym_type(u, row.sym)), u.syms[row.sym].name)
		case .Stage_Out, .Position, .Sample_Mask:
			w(&m, "\t%s out_%s;\n", msl_type(&m, sym_type(u, row.sym)), u.syms[row.sym].name)
		}
	}
	w(&m, "\tint _unused;\n};\n\n")
	for b, bi in c.buffers {
		if !u.buffer_decls[c.buffer_decls[bi]].writeonly {
			emit_buffer_load(&m, b)
		}
	}
	for f in c.funcs {
		if f != c.entry {
			emit_msl_function(&m, f)
		}
	}
	emit_msl_entry(&m)

	out := strings.builder_make()
	if u.layout == .Oplat {
		tmp := strings.builder_make()
		defer strings.builder_destroy(&tmp)
		strings.write_string(&tmp, MSL_PRELUDE)
		if m.uses_tables {
			strings.write_string(&tmp, MSL_OPLAT_TABLES)
		}
		if has_push {
			emit_push_struct(&m, &tmp)
		}
		strings.write_string(&tmp, strings.to_string(m.helpers))
		strings.write_string(&tmp, strings.to_string(m.b))
		msl_write_marked(&out, strings.to_string(tmp))
	} else {
		strings.write_string(&out, MSL_PRELUDE)
		emit_uniform_struct(&m, &out)
		strings.write_string(&out, strings.to_string(m.helpers))
		strings.write_string(&out, strings.to_string(m.b))
	}
	return strings.to_string(out)
}

@(private)
msl_write_marked :: proc(out: ^strings.Builder, s: string) {
	rest := s
	for len(rest) > 0 {
		nl := strings.index_byte(rest, '\n')
		line := rest if nl < 0 else rest[:nl + 1]
		rest = "" if nl < 0 else rest[nl + 1:]
		if strings.has_prefix(line, "inline ") {
			strings.write_string(out, "__attribute__((always_inline)) ")
			strings.write_string(out, line)
		} else if strings.has_prefix(line, "template<") {
			if idx := strings.index(line, "> inline "); idx >= 0 {
				strings.write_string(out, line[:idx + 2])
				strings.write_string(out, "__attribute__((always_inline)) ")
				strings.write_string(out, line[idx + 2:])
			} else {
				strings.write_string(out, line)
			}
		} else {
			strings.write_string(out, line)
		}
	}
}

@(private)
MSL_OPLAT_TABLES :: `
struct Tex2D       { texture2d<float> t; };
struct Tex2DArray  { texture2d_array<float> t; };
struct ITex2D      { texture2d<int> t; };
struct UTex2D      { texture2d<uint> t; };
struct Img2DW      { texture2d<float, access::write> t; };
struct Img2DRW     { texture2d<float, access::read_write> t; };
struct Img2DArrayW { texture2d_array<float, access::write> t; };
struct Img2DArrayRW{ texture2d_array<float, access::read_write> t; };
struct UImg2DRW    { texture2d<uint, access::read_write> t; };
struct IImg2DRW    { texture2d<int, access::read_write> t; };
struct Smp         { sampler s; };

struct Tables {
	constant Tex2D        *tex2d;
	constant Tex2DArray   *tex2d_array;
	constant ITex2D       *itex2d;
	constant UTex2D       *utex2d;
	constant Img2DW       *img2d_w;
	constant Img2DRW      *img2d_rw;
	constant Img2DArrayW  *img2d_array_w;
	constant Img2DArrayRW *img2d_array_rw;
	constant UImg2DRW     *uimg2d_rw;
	constant IImg2DRW     *iimg2d_rw;
};
static_assert(sizeof(Tables) == 80, "");
static_assert(__builtin_offsetof(Tables, tex2d) == 0, "");
static_assert(__builtin_offsetof(Tables, tex2d_array) == 8, "");
static_assert(__builtin_offsetof(Tables, itex2d) == 16, "");
static_assert(__builtin_offsetof(Tables, utex2d) == 24, "");
static_assert(__builtin_offsetof(Tables, img2d_w) == 32, "");
static_assert(__builtin_offsetof(Tables, img2d_rw) == 40, "");
static_assert(__builtin_offsetof(Tables, img2d_array_w) == 48, "");
static_assert(__builtin_offsetof(Tables, img2d_array_rw) == 56, "");
static_assert(__builtin_offsetof(Tables, uimg2d_rw) == 64, "");
static_assert(__builtin_offsetof(Tables, iimg2d_rw) == 72, "");

`

@(private)
w :: proc(m: ^Msl, format: string, args: ..any) {
	fmt.sbprintf(&m.b, format, ..args)
}

@(private)
tabs :: proc(m: ^Msl) {
	for _ in 0 ..< m.indent {
		strings.write_byte(&m.b, '\t')
	}
}

@(private)
MSL_PRELUDE :: `#include <metal_stdlib>
using namespace metal;

// GLSL semantics: x - y * floor(x / y) (Metal's fmod truncates).
template<typename T, typename U> inline T oksl_mod(T x, U y) { return x - y * floor(x / y); }

template<int C, int R> inline matrix<float, C, R> oksl_comp_mult(matrix<float, C, R> a, matrix<float, C, R> b) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = a[i] * b[i];
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_comp_div(matrix<float, C, R> a, matrix<float, C, R> b) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = a[i] / b[i];
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_add_s(matrix<float, C, R> a, float s) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = a[i] + s;
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_sub_s(matrix<float, C, R> a, float s) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = a[i] - s;
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_s_sub(float s, matrix<float, C, R> a) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = s - a[i];
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_div_s(matrix<float, C, R> a, float s) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = a[i] / s;
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_s_div(float s, matrix<float, C, R> a) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = s / a[i];
	return m;
}
template<int C, int R> inline bool oksl_meq(matrix<float, C, R> a, matrix<float, C, R> b) {
	for (int i = 0; i < C; i++) if (any(a[i] != b[i])) return false;
	return true;
}
template<int C, int R> inline matrix<float, C, R> oksl_outer(vec<float, R> c, vec<float, C> r) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) m[i] = c * r[i];
	return m;
}
template<int C, int R> inline matrix<float, C, R> oksl_diag(float s) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) for (int j = 0; j < R; j++) m[i][j] = i == j ? s : 0.0f;
	return m;
}
template<int C, int R, int C2, int R2> inline matrix<float, C, R> oksl_resize(matrix<float, C2, R2> a) {
	matrix<float, C, R> m;
	for (int i = 0; i < C; i++) for (int j = 0; j < R; j++) m[i][j] = (i < C2 && j < R2) ? a[i][j] : (i == j ? 1.0f : 0.0f);
	return m;
}
inline float2x2 oksl_inverse(float2x2 m) {
	float d = 1.0f / determinant(m);
	return float2x2(float2(m[1][1], -m[0][1]) * d, float2(-m[1][0], m[0][0]) * d);
}
inline float3x3 oksl_inverse(float3x3 m) {
	float3 a = m[0], b = m[1], c = m[2];
	float3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
	float d = 1.0f / dot(a, r0);
	return transpose(float3x3(r0, r1, r2)) * d;
}
inline float4x4 oksl_inverse(float4x4 m) {
	float4x4 r;
	float d = 0.0f;
	for (int c = 0; c < 4; c++) for (int k = 0; k < 4; k++) {
		float s[9]; int n = 0;
		for (int cc = 0; cc < 4; cc++) { if (cc == k) continue; for (int rr = 0; rr < 4; rr++) { if (rr == c) continue; s[n++] = m[cc][rr]; } }
		float det3 = s[0] * (s[4] * s[8] - s[7] * s[5]) - s[3] * (s[1] * s[8] - s[7] * s[2]) + s[6] * (s[1] * s[5] - s[4] * s[2]);
		r[c][k] = ((c + k) % 2 == 0 ? 1.0f : -1.0f) * det3;
	}
	for (int i = 0; i < 4; i++) d += m[0][i] * r[i][0];
	return r * (1.0f / d);
}

`

// ---- types ------------------------------------------------------------------------------

@(private)
msl_scalar :: proc(b: Base) -> string {
	#partial switch b {
	case .Bool:
		return "bool"
	case .Int:
		return "int"
	case .Uint, .Texture, .Sampler_Handle:
		return "uint"
	case .Void:
		return "void"
	}
	return "float"
}

@(private)
msl_type :: proc(m: ^Msl, t: Type) -> string {
	if t.array > 0 {
		return fmt.aprintf("array<%s, %d>", msl_type(m, elem_type(t)), t.array)
	}
	if t.base == .Struct {
		return fmt.aprintf("ok_%s", m.u.structs[t.strukt].name)
	}
	if is_matrix(t) {
		return fmt.aprintf("float%dx%d", t.cols, t.rows)
	}
	if is_handle(t) {
		return "uint"
	}
	if t.rows > 1 {
		return fmt.aprintf("%s%d", msl_scalar(t.base), t.rows)
	}
	return msl_scalar(t.base)
}

// ---- uniform block ----------------------------------------------------------------------

@(private)
Msl_Member :: struct {
	name:   string,
	type:   Type,
	offset: int,
}

// The uniform struct, padded to the std140 offsets the SPIR-V uses: vec3s
// are packed_float3, matrices and array elements are float4 rows.
@(private)
emit_uniform_struct :: proc(m: ^Msl, out: ^strings.Builder) {
	members := make([dynamic]Msl_Member, context.temp_allocator)
	if m.c.header {
		for b in builtin_members() {
			append(&members, Msl_Member{b.name, b.type, b.offset})
		}
	}
	for s in m.c.uniforms {
		sym := m.u.syms[s]
		append(&members, Msl_Member{uniform_member_name(sym, m.u.layout), ty(m.u, sym.type), sym.index})
	}
	strings.write_string(out, "struct Oksl_Uniforms {\n")
	cur := 0
	pad := 0
	for mem in members {
		if mem.offset > cur {
			fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, mem.offset - cur)
			pad += 1
		}
		t := mem.type
		sb := msl_scalar(.Uint if t.base == .Bool else t.base)
		_, size := std140(t)
		switch {
		case t.array > 0:
			e := elem_type(t)
			n := int(t.array) * max(int(e.cols), 1)
			fmt.sbprintf(out, "\t%s4 %s[%d];\n", sb, mem.name, n)
		case t.cols > 0:
			fmt.sbprintf(out, "\tfloat4 %s[%d];\n", mem.name, t.cols)
		case t.rows == 3:
			fmt.sbprintf(out, "\tpacked_%s3 %s;\n", sb, mem.name)
		case t.rows > 1:
			fmt.sbprintf(out, "\t%s%d %s;\n", sb, t.rows, mem.name)
		case:
			fmt.sbprintf(out, "\t%s %s;\n", sb, mem.name)
		}
		cur = mem.offset + size
	}
	if cur < m.c.block_size {
		fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, m.c.block_size - cur)
	}
	strings.write_string(out, "};\n\n")
}

// ---- push block (Layout.Oplat) ---------------------------------------------------------

@(private)
msl_push_ptr_pointee_type :: proc(u: ^Unit, t: Type) -> string {
	if t.base == .Struct {
		return fmt.aprintf("oksl_push_%s", u.structs[t.strukt].name)
	}
	if is_matrix(t) {
		if t.cols == 3 && t.rows == 3 {
			return "oksl_push_mat3"
		}
		return fmt.aprintf("float%dx%d", t.cols, t.rows)
	}
	sb := msl_scalar(t.base)
	if is_vector(t) {
		return fmt.aprintf("packed_%s%d", sb, t.rows)
	}
	return sb
}

@(private)
msl_push_field_decl :: proc(out: ^strings.Builder, u: ^Unit, name: string, t: Type, is_ptr := false, readonly := true) {
	if is_ptr {
		qual := "const device" if readonly else "device"
		fmt.sbprintf(out, "\t%s %s* ok_%s;\n", qual, msl_push_ptr_pointee_type(u, t), name)
		return
	}
	et := elem_type(t) if t.array > 0 else t
	arr := fmt.tprintf("[%d]", t.array) if t.array > 0 else ""
	if is_handle(et) || et.base == .Image {
		fmt.sbprintf(out, "\tuint ok_%s%s;\n", name, arr)
		return
	}
	if et.base == .Struct {
		fmt.sbprintf(out, "\toksl_push_%s ok_%s%s;\n", u.structs[et.strukt].name, name, arr)
		return
	}
	if is_matrix(et) {
		if et.cols == 3 && et.rows == 3 {
			fmt.sbprintf(out, "\tpacked_float3 ok_%s%s[3];\n", name, arr)
		} else {
			fmt.sbprintf(out, "\tfloat%dx%d ok_%s%s;\n", et.cols, et.rows, name, arr)
		}
		return
	}
	sb := msl_scalar(et.base) if et.base != .Bool else "uint"
	if is_vector(et) {
		fmt.sbprintf(out, "\tpacked_%s%d ok_%s%s;\n", sb, et.rows, name, arr)
	} else {
		fmt.sbprintf(out, "\t%s ok_%s%s;\n", sb, name, arr)
	}
}

@(private)
msl_push_unpack :: proc(m: ^Msl, ref: string, t: Type) -> string {
	u := m.u
	if t.array > 0 {
		e := elem_type(t)
		elems := make([dynamic]string, 0, int(t.array), context.temp_allocator)
		for i in 0 ..< int(t.array) {
			append(&elems, msl_push_unpack(m, fmt.aprintf("%s[%d]", ref, i), e))
		}
		return fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(elems[:], ", "))
	}
	if t.base == .Struct {
		return fmt.aprintf("oksl_unpack_%s(%s)", u.structs[t.strukt].name, ref)
	}
	if is_matrix(t) {
		if t.cols == 3 && t.rows == 3 {
			return fmt.aprintf("oksl_unpack_mat3(%s)", ref)
		}
		return ref
	}
	if t.base == .Bool {
		if is_vector(t) {
			return fmt.aprintf("(uint%d(%s) != uint%d(0u))", t.rows, ref, t.rows)
		}
		return fmt.aprintf("(%s != 0u)", ref)
	}
	if is_vector(t) {
		return fmt.aprintf("%s(%s)", msl_type(m, t), ref)
	}
	return ref
}

@(private)
msl_push_read :: proc(m: ^Msl, sym: Symbol) -> string {
	t := ty(m.u, sym.type)
	if t.array > 0 {
		return fmt.aprintf("oksl_push_arr_%s(u)", sym.name)
	}
	return msl_push_unpack(m, fmt.aprintf("u.ok_%s", sym.name), t)
}

@(private)
emit_push_struct :: proc(m: ^Msl, out: ^strings.Builder) {
	u := m.u
	c := m.c
	for sd, st_idx in u.structs {
		if i32(st_idx) == c.push.record_struct {
			continue
		}
		fmt.sbprintf(out, "struct ok_%s {{\n", sd.name)
		for f in u.fields[sd.fields.start:][:sd.fields.count] {
			fmt.sbprintf(out, "\t%s ok_%s;\n", msl_type(m, ty(u, f.type)), f.name)
		}
		strings.write_string(out, "};\n\n")
	}

	seen_const := make([]bool, len(u.structs), context.temp_allocator)
	seen_dev := make([]bool, len(u.structs), context.temp_allocator)
	has_mat3_const := false
	has_mat3_dev := false
	has_ptr_mat3 := false
	scan_push :: proc(u: ^Unit, t: Type, seen: []bool, has_mat3: ^bool) {
		if t.array > 0 {
			scan_push(u, elem_type(t), seen, has_mat3)
			return
		}
		if is_matrix(t) {
			if t.cols == 3 && t.rows == 3 {
				has_mat3^ = true
			}
			return
		}
		if t.base == .Struct {
			if seen[t.strukt] {
				return
			}
			seen[t.strukt] = true
			for f in struct_fields(u, t.strukt) {
				scan_push(u, ty(u, f.type), seen, has_mat3)
			}
		}
	}
	for sid in c.push.fields {
		sym := u.syms[sid]
		st := sym_type(u, sid)
		if sym.storage == .Push_Field {
			scan_push(u, st, seen_const, &has_mat3_const)
		} else if sym.storage == .Push_Ptr {
			if !sym.writeonly {
				scan_push(u, st, seen_dev, &has_mat3_dev)
			} else {
				// Still emit the pointee struct definition even for writeonly pointers.
				dummy := false
				scan_push(u, st, seen_dev, &dummy)
			}
			if is_matrix(st) && st.cols == 3 && st.rows == 3 {
				has_ptr_mat3 = true
			}
		}
	}
	if has_ptr_mat3 {
		strings.write_string(out, "struct oksl_push_mat3 {\n\tpacked_float3 c[3];\n};\nstatic_assert(sizeof(oksl_push_mat3) == 36, \"\");\nstatic_assert(alignof(oksl_push_mat3) == 4, \"\");\n\n")
	}
	if has_mat3_const {
		strings.write_string(out, "inline float3x3 oksl_unpack_mat3(constant packed_float3* m) {\n\treturn float3x3(float3(m[0]), float3(m[1]), float3(m[2]));\n}\n\n")
	}
	if has_mat3_dev {
		strings.write_string(out, "inline float3x3 oksl_unpack_mat3(const device packed_float3* m) {\n\treturn float3x3(float3(m[0]), float3(m[1]), float3(m[2]));\n}\n\n")
	}

	for sd, st_idx in u.structs {
		if !seen_const[st_idx] && !seen_dev[st_idx] {
			continue
		}
		pname := fmt.tprintf("oksl_push_%s", sd.name)
		fields := struct_fields(u, i32(st_idx))
		if len(fields) == 0 {
			fmt.sbprintf(out, "struct %s {{\n\tuint _unused;\n}};\n\n", pname)
			continue
		}
		st_size, st_align, _ := odin_layout(u, Type{base = .Struct, strukt = i32(st_idx)})
		fmt.sbprintf(out, "struct %s {{\n", pname)
		cur := 0
		pad := 0
		for f, fi in fields {
			ft := ty(u, f.type)
			off := odin_field_offset(u, i32(st_idx), i32(fi))
			fsize, _, _ := odin_layout(u, ft)
			if off > cur {
				fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, off - cur)
				pad += 1
			}
			msl_push_field_decl(out, u, f.name, ft)
			cur = off + fsize
		}
		if cur < st_size {
			fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, st_size - cur)
		}
		strings.write_string(out, "};\n")
		fmt.sbprintf(out, "static_assert(sizeof(%s) == %d, \"\");\n", pname, st_size)
		fmt.sbprintf(out, "static_assert(alignof(%s) == %d, \"\");\n", pname, st_align)
		for f, fi in fields {
			off := odin_field_offset(u, i32(st_idx), i32(fi))
			fmt.sbprintf(out, "static_assert(__builtin_offsetof(%s, ok_%s) == %d, \"\");\n", pname, f.name, off)
		}
		if i32(st_idx) == c.push.record_struct {
			strings.write_string(out, "\n")
			continue
		}
		parts := make([dynamic]string, 0, len(fields), context.temp_allocator)
		for f in fields {
			append(&parts, msl_push_unpack(m, fmt.aprintf("p.ok_%s", f.name), ty(u, f.type)))
		}
		body := strings.join(parts[:], ", ")
		if seen_const[st_idx] {
			fmt.sbprintf(out, "inline ok_%s oksl_unpack_%s(constant %s& p) {{\n\treturn ok_%s{{%s}};\n}}\n\n", sd.name, sd.name, pname, sd.name, body)
		}
		if seen_dev[st_idx] {
			fmt.sbprintf(out, "inline ok_%s oksl_unpack_%s(const device %s& p) {{\n\treturn ok_%s{{%s}};\n}}\n\n", sd.name, sd.name, pname, sd.name, body)
		}
	}

	fmt.sbprintf(out, "struct ok_%s {{\n", c.push.name)
	cur := 0
	pad := 0
	for sid in c.push.fields {
		sym := u.syms[sid]
		t := ty(u, sym.type)
		is_ptr := sym.storage == .Push_Ptr
		fsize: int
		#partial switch sym.storage {
		case .Push_Ptr:
			fsize = GPU_PTR_SIZE
		case .Push_Texture, .Push_Sampler, .Push_Image:
			fsize = HANDLE_SIZE
		case:
			fsize, _, _ = odin_layout(u, t)
		}
		if sym.index > cur {
			fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, sym.index - cur)
			pad += 1
		}
		msl_push_field_decl(out, u, sym.name, t, is_ptr, sym.readonly)
		cur = sym.index + fsize
	}
	if cur < c.push.size {
		fmt.sbprintf(out, "\tchar _pad%d[%d];\n", pad, c.push.size - cur)
	}
	strings.write_string(out, "};\n")
	fmt.sbprintf(out, "static_assert(sizeof(ok_%s) == %d, \"\");\n", c.push.name, c.push.size)
	fmt.sbprintf(out, "static_assert(alignof(ok_%s) == %d, \"\");\n", c.push.name, c.push.align)
	for sid in c.push.fields {
		sym := u.syms[sid]
		fmt.sbprintf(out, "static_assert(__builtin_offsetof(ok_%s, ok_%s) == %d, \"\");\n", c.push.name, sym.name, sym.index)
	}
	strings.write_string(out, "\n")

	for sid in c.push.fields {
		sym := u.syms[sid]
		if sym.storage != .Push_Field {
			continue
		}
		t := ty(u, sym.type)
		if t.array > 0 {
			body := msl_push_unpack(m, fmt.aprintf("u.ok_%s", sym.name), t)
			fmt.sbprintf(out, "inline %s oksl_push_arr_%s(constant ok_%s& u) {{\n\treturn %s;\n}}\n\n", msl_type(m, t), sym.name, c.push.name, body)
		}
	}
}

// The uniform struct member `sym` reads. Built-ins go by their block
// offset: the checker's internal alias ($channel_resolution, used by
// child.eval) names the iChannelResolution member.
@(private)
uniform_member_name :: proc(sym: Symbol, layout := Layout.Sdl_Gpu) -> string {
	if sym.storage == .Builtin_Uniform {
		if in_, ok := input_at_offset(sym.index, layout); ok {
			return INPUTS[in_].name
		}
		return builtin_members()[builtin_member_index(sym.index)].name
	}
	if sym.name == NUM_GROUPS_SYM {
		return "oksl_num_work_groups"
	}
	return fmt.aprintf("ok_%s", sym.name)
}

@(private)
msl_oplat_record_field :: proc(u: ^Unit, st: i32, offset: int) -> string {
	for f, fi in struct_fields(u, st) {
		if odin_field_offset(u, st, i32(fi)) == offset {
			return f.name
		}
	}
	return ""
}

// How to read uniform `sym` as a value of its GLSL type, and element `i`
// of a uniform array (`idx` is the index expression text, or `const_idx >= 0`).
@(private)
uniform_read :: proc(m: ^Msl, sym: Symbol, idx: string = "", const_idx := -1) -> string {
	t := ty(m.u, sym.type)
	name := uniform_member_name(sym, m.u.layout)
	if m.c.push.fixed_rule {
		fname := msl_oplat_record_field(m.u, m.c.push.record_struct, sym.index)
		if t.array > 0 {
			if idx == "" && const_idx < 0 {
				return fmt.aprintf("oksl_array_%s(u)", name)
			}
			et := elem_type(t)
			if const_idx >= 0 {
				ci := clamp(const_idx, 0, int(t.array) - 1)
				return msl_push_unpack(m, fmt.aprintf("u.ok_u->ok_%s[%d]", fname, ci), et)
			}
			return msl_push_unpack(m, fmt.aprintf("u.ok_u->ok_%s[uint(clamp(int(%s), 0, %d))]", fname, idx, int(t.array) - 1), et)
		}
		return msl_push_unpack(m, fmt.aprintf("u.ok_u->ok_%s", fname), t)
	}
	ref := fmt.aprintf("u.%s", name)
	elem := t
	if t.array > 0 {
		elem = elem_type(t)
		if idx == "" {
			// The whole array: one helper per uniform.
			return fmt.aprintf("oksl_array_%s(u)", name)
		}
		if elem.cols > 0 {
			return fmt.aprintf("oksl_load_%s(u, %s)", name, idx)
		}
		ref = fmt.aprintf("u.%s[%s]", name, idx)
		return component_view(ref, elem, true)
	}
	if t.cols > 0 {
		cols := make([dynamic]string, context.temp_allocator)
		for c in 0 ..< int(t.cols) {
			append(&cols, component_view(fmt.aprintf("%s[%d]", ref, c), column_type(t), true))
		}
		return fmt.aprintf("float%dx%d(%s)", t.cols, t.rows, strings.join(cols[:], ", "))
	}
	return component_view(ref, t, false)
}

// A value of type `t` from a stored member: `wide` members are 4-wide.
@(private)
component_view :: proc(ref: string, t: Type, wide: bool) -> string {
	if t.base == .Bool {
		inner := component_view(ref, with_base(t, .Uint), wide)
		if t.rows == 1 {
			return fmt.aprintf("(%s != 0u)", inner)
		}
		return fmt.aprintf("(%s != uint%d(0u))", inner, t.rows)
	}
	sb := msl_scalar(t.base)
	switch t.rows {
	case 1:
		return fmt.aprintf("%s.x", ref) if wide else ref
	case 2:
		return fmt.aprintf("%s.xy", ref) if wide else ref
	case 3:
		return fmt.aprintf("%s.xyz", ref) if wide else fmt.aprintf("%s3(%s)", sb, ref)
	}
	return ref
}

// Helpers for uniform arrays of matrices and whole uniform arrays.
@(private)
uniform_helpers :: proc(m: ^Msl) {
	syms := make([dynamic]Sym_Id, context.temp_allocator)
	for s, i in m.u.syms {
		if i > 0 && s.index >= 0 && (s.storage == .Uniform || s.storage == .Builtin_Uniform) && ty(m.u, s.type).array > 0 {
			append(&syms, Sym_Id(i))
		}
	}
	done := make(map[string]bool, context.temp_allocator)
	for id in syms {
		sym := m.u.syms[id]
		t := ty(m.u, sym.type)
		e := elem_type(t)
		name := uniform_member_name(sym, m.u.layout)
		// Built-ins can have two symbols ($channel_resolution and a
		// declared iChannelResolution).
		if done[name] {
			continue
		}
		done[name] = true
		if e.cols > 0 && !m.c.push.fixed_rule {
			cols := make([dynamic]string, context.temp_allocator)
			for c in 0 ..< int(e.cols) {
				append(&cols, component_view(fmt.aprintf("u.%s[i * %d + %d]", name, e.cols, c), column_type(e), true))
			}
			fmt.sbprintf(&m.helpers, "inline %s oksl_load_%s(constant Oksl_Uniforms& u, int i) {{ return %s(%s); }}\n", msl_type(m, e), name, msl_type(m, e), strings.join(cols[:], ", "))
		}
		elems := make([dynamic]string, context.temp_allocator)
		for i in 0 ..< int(t.array) {
			append(&elems, uniform_read(m, sym, fmt.tprintf("%d", i), i))
		}
		param := fmt.tprintf("constant ok_%s& u", m.c.push.name) if m.c.push.fixed_rule else "constant Oksl_Uniforms& u"
		fmt.sbprintf(&m.helpers, "inline %s oksl_array_%s(%s) {{ return %s{{%s}}; }}\n", msl_type(m, t), name, param, msl_type(m, t), strings.join(elems[:], ", "))
	}
	strings.write_string(&m.helpers, "\n")
}

// ---- functions --------------------------------------------------------------------------

@(private)
emit_msl_function :: proc(m: ^Msl, f: Func_Id) {
	u := m.u
	fn := u.funcs[f]
	ps := fparams(u, f)
	m.temp_id = 0
	m.in_entry = true
	m.cur_ret = T_VOID
	strings.builder_reset(&m.fn_vars)
	img_params := 0
	for p in ps {
		if ty(u, p.type).base == .Image {
			img_params += 1
		}
	}
	if img_params > 0 {
		w(m, "template<")
		for k in 0 ..< img_params {
			if k > 0 {
				w(m, ", ")
			}
			w(m, "access oksl_a%d", k)
		}
		w(m, ">\n")
	}
	if u.layout == .Oplat {
		w(m, "inline ")
	}
	w(m, "%s ok_%s(", msl_type(m, ty(u, fn.ret)), fn.name)
	img_idx := 0
	for p, i in ps {
		if i > 0 {
			w(m, ", ")
		}
		pt := ty(u, p.type)
		name := p.name if p.name != "" else fmt.tprintf("_unnamed%d", i)
		switch {
		case is_handle(pt):
			w(m, "uint ok_%s", name)
		case pt.base == .Sampler && u.layout == .Oplat:
			pfx := "okp" if msl_shadows_channel(m, name) else "ok"
			w(m, "uint %s_%s_tex, uint %s_%s_smp", pfx, name, pfx, name)
		case pt.base == .Sampler:
			pfx := "okp" if msl_shadows_channel(m, name) else "ok"
			w(m, "%s %s_%s_tex, sampler %s_%s_smp", msl_texture_type(pt), pfx, name, pfx, name)
		case pt.base == .Image:
			w(m, "texture2d<%s, oksl_a%d> okp_%s_img", msl_scalar(image_texel_base(pt)), img_idx, name)
			img_idx += 1
		case p.qual != .In:
			w(m, "thread %s& ok_%s", msl_type(m, pt), name)
		case:
			w(m, "%s ok_%s", msl_type(m, pt), name)
		}
	}
	if len(ps) > 0 {
		w(m, ", ")
	}
	w(m, "%s) {{\n", m.params)
	outer := m.b
	m.b = strings.builder_make()
	m.indent = 1
	m.in_entry = false
	m.cur_ret = ty(u, fn.ret)
	if u.layout == .Oplat && m.has_discard {
		w(m, "\tif (g._discarded) %s\n", msl_discard_return(m))
	}
	body := u.func_decls[fn.decl].body
	for st in list(u, body != 0 ? u.stmts[body].body : {}) {
		msl_stmt(m, Stmt_Id(st))
	}
	if ty(u, fn.ret) != T_VOID && !always_returns(u, body) {
		w(m, "\treturn {{}};\n")
	}
	m.indent = 0
	fn_body := strings.to_string(m.b)
	m.b = outer
	strings.write_string(&m.b, strings.to_string(m.fn_vars))
	strings.write_string(&m.b, fn_body)
	w(m, "}\n\n")
}

// Element i of a storage buffer or push pointer, from its words at `buf_stride` /
// `buf_field_offset` (`oksl_buffer_<name>(words, i)`).
@(private)
emit_buffer_load :: proc(m: ^Msl, b: Sym_Id) {
	u := m.u
	t := sym_type(u, b)
	stride := buf_stride(u, t)
	w(m, "static %s oksl_buffer_%s(const device uint* w, uint i) {{\n", msl_type(m, t), u.syms[b].name)
	w(m, "\tuint b = i * %du;\n\treturn ", stride / 4)
	value :: proc(m: ^Msl, t: Type, word: int) {
		u := m.u
		if t.array > 0 {
			et := elem_type(t)
			step := buf_stride(u, et) / 4
			w(m, "%s{{", msl_type(m, t))
			for k in 0 ..< int(t.array) {
				w(m, ", " if k > 0 else "")
				value(m, et, word + k * step)
			}
			w(m, "}}")
			return
		}
		if t.base == .Struct {
			w(m, "%s{{", msl_type(m, t))
			for f, i in struct_fields(u, t.strukt) {
				ft := ty(u, f.type)
				off := buf_field_offset(u, t.strukt, i32(i))
				w(m, ", " if i > 0 else "")
				value(m, ft, word + off / 4)
			}
			w(m, "}}")
			return
		}
		if is_matrix(t) {
			ct := column_type(t)
			step := odin_matrix_stride(t) / 4
			w(m, "%s(", msl_type(m, t))
			for c in 0 ..< int(t.cols) {
				w(m, ", " if c > 0 else "")
				value(m, ct, word + c * step)
			}
			w(m, ")")
			return
		}
		if t.rows > 1 {
			w(m, "%s(", msl_type(m, t))
		}
		for i in 0 ..< int(t.rows) {
			w(m, ", " if i > 0 else "")
			#partial switch t.base {
			case .Float:
				w(m, "as_type<float>(w[b + %du])", word + i)
			case .Int:
				w(m, "as_type<int>(w[b + %du])", word + i)
			case:
				w(m, "w[b + %du]", word + i)
			}
		}
		if t.rows > 1 {
			w(m, ")")
		}
	}
	value(m, t, 0)
	w(m, ";\n}}\n\n")
}

@(private)
emit_msl_entry :: proc(m: ^Msl) {
	u := m.u
	c := m.c
	vertex := u.stage == .Vertex
	compute := u.stage == .Compute
	has_block := false
	num_samplers := 0
	for ch, i in c.channels {
		if ch != 0 {
			num_samplers = i + 1
		}
	}
	for row in c.interface {
		has_block ||= row.kind == .Uniform_Block
	}
	uniform_helpers(m)
	inputs := 0
	if !compute {
		// Vertex inputs are [[attribute(N)]]; what passes between the stages is
		// [[user(locnN)]], as SPIRV-Cross (and so SDL_shadercross) names it.
		w(m, "struct Oksl_In {{\n")
		for row in c.interface {
			sym := u.syms[row.sym]
			#partial switch row.kind {
			case .Stage_In:
				if vertex {
					w(m, "\t%s in_%s [[attribute(%d)]];\n", msl_type(m, ty(u, sym.type)), sym.name, row.binding)
				} else {
					w(m, "\t%s in_%s [[user(locn%d)%s]];\n", msl_type(m, ty(u, sym.type)), sym.name, row.binding, ", flat" if row.flat else "")
				}
			case .Frag_Coord:
				w(m, "\tfloat4 in_%s [[position]];\n", sym.name)
			case .Front_Facing:
				w(m, "\tbool in_%s [[front_facing]];\n", sym.name)
			case:
				continue
			}
			inputs += 1
		}
		w(m, "}};\n\nstruct Oksl_Out {{\n")
		for row in c.interface {
			sym := u.syms[row.sym]
			#partial switch row.kind {
			case .Stage_Out:
				if vertex {
					w(m, "\t%s out_%s [[user(locn%d)]];\n", msl_type(m, ty(u, sym.type)), sym.name, row.binding)
				} else {
					w(m, "\t%s out_%s [[color(%d)]];\n", msl_type(m, ty(u, sym.type)), sym.name, row.binding)
				}
			case .Position:
				w(m, "\tfloat4 out_%s [[position]];\n", sym.name)
			case .Sample_Mask:
				w(m, "\tuint out_%s [[sample_mask]];\n", sym.name)
			}
		}
		w(m, "}};\n\n")
	}
	stage := STAGE_RULES[u.stage]
	w(m, "%s %s %s(", stage.msl_qualifier, "void" if compute else "Oksl_Out", MSL_ENTRY)
	sep := ""
	if inputs > 0 {
		w(m, "Oksl_In oksl_in [[stage_in]]")
		sep = ", "
	}
	for row in c.interface {
		#partial switch row.kind {
		case .Vertex_ID:
			// Built-ins of a vertex function are its parameters.
			w(m, "%suint oksl_vertex_id [[vertex_id]]", sep)
			sep = ", "
		case .Instance_ID:
			w(m, "%suint oksl_instance_id [[instance_id]]", sep)
			sep = ", "
		case .Global_Invocation_ID:
			w(m, "%suint3 oksl_global_id [[thread_position_in_grid]]", sep)
			sep = ", "
		case .Local_Invocation_ID:
			w(m, "%suint3 oksl_local_id [[thread_position_in_threadgroup]]", sep)
			sep = ", "
		case .Work_Group_ID:
			w(m, "%suint3 oksl_group_id [[threadgroup_position_in_grid]]", sep)
			sep = ", "
		case .Num_Work_Groups:
			w(m, "%suint3 oksl_num_groups [[threadgroups_per_grid]]", sep)
			sep = ", "
		case .Local_Invocation_Index:
			w(m, "%suint oksl_local_index [[thread_index_in_threadgroup]]", sep)
			sep = ", "
		case .Uniform_Block:
			w(m, "%sconstant Oksl_Uniforms& u [[buffer(%d)]]", sep, row.binding)
			sep = ", "
		case .Push_Block:
			w(m, "%sconstant ok_%s& u [[buffer(%d)]]", sep, c.push.name, row.binding)
			sep = ", "
		case .Channel:
			n := u.syms[row.sym].name
			w(m, "%s%s ok_%s_tex [[texture(%d)]], sampler ok_%s_smp [[sampler(%d)]]", sep, msl_texture_type(sym_type(u, row.sym)), n, row.binding, n, row.binding)
			sep = ", "
		case .Storage_Image:
			sym := u.syms[row.sym]
			w(m, "%s%s ok_%s_img [[texture(%d)]]", sep, msl_image_type(ty(u, sym.type)), sym.name, num_samplers + sym.index)
			sep = ", "
		case .Buffer:
			// SDL_GPU's storage buffers follow the uniform buffers.
			sym := u.syms[row.sym]
			bd := u.buffer_decls[c.buffer_decls[sym.index]]
			qual := "const device uint*" if bd.readonly else "device uint*"
			w(m, "%s%s oksl_buf_%s [[buffer(%d)]]", sep, qual, sym.name, sym.index + (1 if has_block else 0))
			sep = ", "
		}
	}
	if m.uses_tables {
		w(m, "%sconstant Tables& tables [[buffer(1)]]", sep)
		sep = ", "
	}
	if m.uses_samplers {
		w(m, "%sconstant Smp* oksl_smp [[buffer(2)]]", sep)
		sep = ", "
	}
	w(m, ") {{\n")
	m.indent = 1
	// Stage variables live with the globals (g.in_*, g.out_*), so every
	// function reaches them; the entry copies them across.
	w(m, "\tOksl_Globals g = {{}};\n")
	if m.sh_words > 0 {
		w(m, "\tthreadgroup uint oksl_sh[%d];\n", m.sh_words)
	}
	for row in c.interface {
		#partial switch row.kind {
		case .Stage_In, .Frag_Coord, .Front_Facing:
			n := u.syms[row.sym].name
			w(m, "\tg.in_%s = oksl_in.in_%s;\n", n, n)
		case .Vertex_ID:
			w(m, "\tg.in_%s = int(oksl_vertex_id);\n", u.syms[row.sym].name)
		case .Instance_ID:
			w(m, "\tg.in_%s = int(oksl_instance_id);\n", u.syms[row.sym].name)
		case .Global_Invocation_ID:
			w(m, "\tg.in_%s = oksl_global_id;\n", u.syms[row.sym].name)
		case .Local_Invocation_ID:
			w(m, "\tg.in_%s = oksl_local_id;\n", u.syms[row.sym].name)
		case .Work_Group_ID:
			w(m, "\tg.in_%s = oksl_group_id;\n", u.syms[row.sym].name)
		case .Num_Work_Groups:
			w(m, "\tg.in_%s = oksl_num_groups;\n", u.syms[row.sym].name)
		case .Local_Invocation_Index:
			w(m, "\tg.in_%s = oksl_local_index;\n", u.syms[row.sym].name)
		}
	}
	m.temp_id = 0
	m.in_entry = true
	m.cur_ret = T_VOID
	strings.builder_reset(&m.fn_vars)
	outer := m.b
	m.b = strings.builder_make()
	for st in list(u, u.stmts[u.func_decls[u.funcs[c.entry].decl].body].body) {
		msl_stmt(m, Stmt_Id(st))
	}
	entry_body := strings.to_string(m.b)
	m.b = outer
	strings.write_string(&m.b, strings.to_string(m.fn_vars))
	strings.write_string(&m.b, entry_body)
	if !compute {
		w(m, "\tOksl_Out oksl_out;\n")
		for row in c.interface {
			#partial switch row.kind {
			case .Stage_Out, .Position:
				n := u.syms[row.sym].name
				w(m, "\toksl_out.out_%s = g.out_%s;\n", n, n)
			case .Sample_Mask:
				n := u.syms[row.sym].name
				w(m, "\toksl_out.out_%s = uint(g.out_%s[0]);\n", n, n)
			}
		}
		w(m, "\treturn oksl_out;\n")
	}
	w(m, "}\n")
	m.indent = 0
}

// ---- statements -------------------------------------------------------------------------

@(private)
expr_may_discard :: proc(u: ^Unit, may_discard: []bool, id: Expr_Id) -> bool {
	if id == 0 {
		return false
	}
	e := u.exprs[id]
	if e.kind == .Call && e.call == .User && e.func != 0 && int(e.func) < len(may_discard) && may_discard[e.func] {
		return true
	}
	if expr_may_discard(u, may_discard, e.a) || expr_may_discard(u, may_discard, e.b) || expr_may_discard(u, may_discard, e.c) {
		return true
	}
	for a in list(u, e.args) {
		if expr_may_discard(u, may_discard, Expr_Id(a)) {
			return true
		}
	}
	return false
}

@(private)
stmt_may_discard :: proc(u: ^Unit, may_discard: []bool, id: Stmt_Id) -> bool {
	if id == 0 {
		return false
	}
	st := u.stmts[id]
	#partial switch st.kind {
	case .Discard:
		return true
	case .Block, .Switch:
		for b in list(u, st.body) {
			if stmt_may_discard(u, may_discard, Stmt_Id(b)) {
				return true
			}
		}
	case .Decl:
		for d in list(u, st.decls) {
			if expr_may_discard(u, may_discard, u.vars[d].init) {
				return true
			}
		}
	case .Expr, .Return:
		return expr_may_discard(u, may_discard, st.expr)
	case .If:
		return expr_may_discard(u, may_discard, st.expr) || stmt_may_discard(u, may_discard, st.then_) || stmt_may_discard(u, may_discard, st.else_)
	case .For, .While, .Do_While:
		return stmt_may_discard(u, may_discard, st.init) || expr_may_discard(u, may_discard, st.expr) || expr_may_discard(u, may_discard, st.step) || stmt_may_discard(u, may_discard, st.then_)
	}
	return false
}

@(private)
msl_discard_return :: proc(m: ^Msl) -> string {
	if m.in_entry {
		return "return;" if m.u.stage == .Compute else "return Oksl_Out{};"
	}
	return "return;" if m.cur_ret == T_VOID else "return {};"
}

@(private)
msl_discard_loop_body :: proc(m: ^Msl, id: Stmt_Id, guard: bool) {
	if !guard {
		msl_sub(m, id)
		return
	}
	tabs(m)
	w(m, "{{\n")
	m.indent += 1
	tabs(m)
	w(m, "if (g._discarded) %s\n", msl_discard_return(m))
	if m.u.stmts[id].kind == .Block {
		for b in list(m.u, m.u.stmts[id].body) {
			msl_stmt(m, Stmt_Id(b))
		}
	} else {
		msl_stmt(m, id)
	}
	m.indent -= 1
	tabs(m)
	w(m, "}\n")
}

@(private)
msl_stmt :: proc(m: ^Msl, id: Stmt_Id) {
	u := m.u
	if id == 0 {
		return
	}
	st := u.stmts[id]
	switch st.kind {
	case .Empty:
	case .Block:
		tabs(m)
		w(m, "{{\n")
		m.indent += 1
		for b in list(u, st.body) {
			msl_stmt(m, Stmt_Id(b))
		}
		m.indent -= 1
		tabs(m)
		w(m, "}\n")
	case .Decl:
		msl_decl(m, st, false)
	case .Expr:
		tabs(m)
		w(m, "%s;\n", msl_expr(m, st.expr, true))
		if u.layout == .Oplat && m.has_discard && expr_may_discard(u, m.may_discard, st.expr) {
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
		}
	case .If:
		cond := msl_expr(m, st.expr)
		if u.layout == .Oplat && m.has_discard && expr_may_discard(u, m.may_discard, st.expr) {
			tmp := msl_temp(m, expr_type(u, st.expr))
			tabs(m)
			w(m, "%s = %s;\n", tmp, cond)
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
			cond = tmp
		}
		tabs(m)
		w(m, "if (%s)\n", cond)
		msl_sub(m, st.then_)
		if st.else_ != 0 {
			tabs(m)
			w(m, "else\n")
			msl_sub(m, st.else_)
		}
	case .For:
		tabs(m)
		w(m, "{{\n")
		m.indent += 1
		msl_stmt(m, st.init)
		guard := u.layout == .Oplat && m.has_discard && (stmt_may_discard(u, m.may_discard, st.then_) || expr_may_discard(u, m.may_discard, st.expr) || expr_may_discard(u, m.may_discard, st.step))
		cond := msl_expr(m, st.expr) if st.expr != 0 else ""
		if guard {
			cond = fmt.aprintf("!g._discarded && (%s)", cond) if cond != "" else "!g._discarded"
		}
		tabs(m)
		w(m, "for (; %s; %s)\n", cond, msl_expr(m, st.step, true) if st.step != 0 else "")
		msl_discard_loop_body(m, st.then_, guard)
		if guard {
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
		}
		m.indent -= 1
		tabs(m)
		w(m, "}\n")
	case .While:
		guard := u.layout == .Oplat && m.has_discard && (stmt_may_discard(u, m.may_discard, st.then_) || expr_may_discard(u, m.may_discard, st.expr))
		cond := msl_expr(m, st.expr)
		if guard {
			cond = fmt.aprintf("!g._discarded && (%s)", cond)
		}
		tabs(m)
		w(m, "while (%s)\n", cond)
		msl_discard_loop_body(m, st.then_, guard)
		if guard {
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
		}
	case .Do_While:
		guard := u.layout == .Oplat && m.has_discard && (stmt_may_discard(u, m.may_discard, st.then_) || expr_may_discard(u, m.may_discard, st.expr))
		tabs(m)
		w(m, "do\n")
		msl_discard_loop_body(m, st.then_, guard)
		cond := msl_expr(m, st.expr)
		if guard {
			cond = fmt.aprintf("!g._discarded && (%s)", cond)
		}
		tabs(m)
		w(m, "while (%s);\n", cond)
		if guard {
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
		}
	case .Break:
		tabs(m)
		w(m, "break;\n")
	case .Continue:
		tabs(m)
		w(m, "continue;\n")
	case .Discard:
		tabs(m)
		if u.layout == .Oplat {
			w(m, "{{ g._discarded = true; discard_fragment(); %s }}\n", msl_discard_return(m))
		} else {
			w(m, "discard_fragment();\n")
		}
	case .Switch:
		sel := msl_expr(m, st.expr)
		if u.layout == .Oplat && m.has_discard && expr_may_discard(u, m.may_discard, st.expr) {
			tmp := msl_temp(m, expr_type(u, st.expr))
			tabs(m)
			w(m, "%s = %s;\n", tmp, sel)
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
			sel = tmp
		}
		tabs(m)
		w(m, "switch (%s) {{\n", sel)
		for b in list(u, st.body) {
			sub := u.stmts[b]
			#partial switch sub.kind {
			case .Case:
				tabs(m)
				if expr_type(u, sub.expr) == T_UINT {
					w(m, "case %du:\n", u32(sub.value))
				} else if i32(sub.value) == min(i32) {
					w(m, "case (-2147483647 - 1):\n")
				} else {
					w(m, "case %d:\n", i32(sub.value))
				}
			case .Default:
				tabs(m)
				w(m, "default:\n")
			case .Decl:
				m.indent += 1
				msl_decl(m, sub, true)
				m.indent -= 1
			case:
				m.indent += 1
				msl_stmt(m, Stmt_Id(b))
				m.indent -= 1
			}
		}
		tabs(m)
		w(m, "}\n")
	case .Case, .Default:
		// Emitted by their switch.
	case .Return:
		tabs(m)
		if st.expr != 0 {
			w(m, "return %s;\n", msl_expr(m, st.expr))
		} else {
			w(m, "return;\n")
		}
	}
}

// Local declarations. Directly in a switch body (`split`), C++ forbids
// jumping past an initialization to a later label, so the variable is
// declared bare and assigned.
@(private)
msl_decl :: proc(m: ^Msl, st: Stmt, split: bool) {
	u := m.u
	for d in list(u, st.decls) {
		v := u.vars[d]
		tabs(m)
		t := msl_type(m, sym_type(u, v.sym))
		init := msl_expr(m, v.init) if v.init != 0 else "{}"
		if split {
			w(m, "%s ok_%s; ok_%s = %s;\n", t, v.name, v.name, init)
		} else {
			w(m, "%s ok_%s = %s;\n", t, v.name, init)
		}
		if u.layout == .Oplat && m.has_discard && v.init != 0 && expr_may_discard(u, m.may_discard, v.init) {
			tabs(m)
			w(m, "if (g._discarded) %s\n", msl_discard_return(m))
		}
	}
}

// A sub-statement, always braced.
@(private)
msl_sub :: proc(m: ^Msl, id: Stmt_Id) {
	if m.u.stmts[id].kind == .Block {
		msl_stmt(m, id)
		return
	}
	tabs(m)
	w(m, "{{\n")
	m.indent += 1
	msl_stmt(m, id)
	m.indent -= 1
	tabs(m)
	w(m, "}\n")
}

// ---- expressions ------------------------------------------------------------------------

@(private)
msl_float :: proc(v: f64) -> string {
	s := fmt.aprintf("%.9g", f32(v))
	if !strings.contains_any(s, ".en") {
		s = strings.concatenate({s, ".0"})
	}
	return strings.concatenate({s, "f"})
}

@(private)
msl_shadows_channel :: proc(m: ^Msl, name: string) -> bool {
	for row in m.c.interface {
		if row.kind == .Channel && m.u.syms[row.sym].name == name {
			return true
		}
	}
	return false
}

// Text of a sampler argument: the channel's texture and sampler.
@(private)
msl_sampler :: proc(m: ^Msl, id: Expr_Id) -> (tex, smp: string) {
	e := m.u.exprs[id]
	name := m.u.syms[e.sym].name if e.sym != 0 else e.name
	pfx := "okp" if e.sym != 0 && m.u.syms[e.sym].storage == .Param && msl_shadows_channel(m, name) else "ok"
	return fmt.aprintf("%s_%s_tex", pfx, name), fmt.aprintf("%s_%s_smp", pfx, name)
}

@(private)
msl_handle_u32 :: proc(m: ^Msl, id: Expr_Id) -> string {
	pre := make([dynamic]string, context.temp_allocator)
	if plv, is_ptr := msl_ptr_prepare(m, id, &pre); is_ptr {
		return wrap_pre(pre[:], msl_ptr_read(m, plv))
	}
	e := m.u.exprs[id]
	sym := m.u.syms[e.sym]
	if sym.storage == .Param {
		return fmt.aprintf("ok_%s", sym.name)
	}
	return fmt.aprintf("u.ok_%s", sym.name)
}

@(private)
msl_oplat_channel_u32 :: proc(m: ^Msl, id: Expr_Id) -> (tex_u32, smp_u32: string) {
	u := m.u
	e := u.exprs[id]
	sym := u.syms[e.sym]
	if sym.storage == .Param {
		pfx := "okp" if msl_shadows_channel(m, sym.name) else "ok"
		return fmt.aprintf("%s_%s_tex", pfx, sym.name), fmt.aprintf("%s_%s_smp", pfx, sym.name)
	}
	ch := sym.index
	tsym := u.syms[m.c.push.channel_tex[ch]]
	ssym := u.syms[m.c.push.channel_smp[ch]]
	return fmt.aprintf("u.ok_%s", tsym.name), fmt.aprintf("u.ok_%s", ssym.name)
}

@(private)
msl_oplat_tex_ref :: proc(tex_u32: string, arrayed: bool) -> string {
	return fmt.aprintf("tables.%s[(%s) & 0xFFFFu].t", "tex2d_array" if arrayed else "tex2d", tex_u32)
}

@(private)
msl_oplat_smp_ref :: proc(smp_u32: string) -> string {
	return fmt.aprintf("oksl_smp[(%s) & 0xFFFFu].s", smp_u32)
}

// Text of a storage image argument.
@(private)
msl_image :: proc(m: ^Msl, id: Expr_Id) -> string {
	u := m.u
	e := u.exprs[id]
	if u.layout == .Oplat && e.sym != 0 && u.syms[e.sym].storage == .Push_Image {
		sym := u.syms[e.sym]
		field := "img2d_w" if image_writeonly(ty(u, sym.type)) else "img2d_rw"
		return fmt.aprintf("tables.%s[(u.ok_%s) & 0xFFFFu].t", field, sym.name)
	}
	name := u.syms[e.sym].name if e.sym != 0 else e.name
	pfx := "okp" if e.sym != 0 && u.syms[e.sym].storage == .Param else "ok"
	return fmt.aprintf("%s_%s_img", pfx, name)
}

@(private)
Msl_Ptr_LV :: struct {
	ref:       string,
	type:      Type,
	swz:       [4]u8,
	swz_len:   int,
	is_packed: bool,
	vec_ref:   string,
	vec_idx:   string,
}

@(private)
msl_ptr_clamped_index :: proc(m: ^Msl, expr: Expr_Id, limit: int, pre: ^[dynamic]string) -> string {
	ix := m.u.exprs[expr]
	if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
		return fmt.aprintf("%du", u32(clamp(int(ix.value), 0, limit - 1)))
	}
	itmp := msl_temp(m, T_UINT)
	append(pre, fmt.aprintf("(%s = uint(clamp(int(%s), 0, %d)))", itmp, msl_expr(m, expr), limit - 1))
	return itmp
}

@(private)
msl_ptr_prepare :: proc(m: ^Msl, id: Expr_Id, pre: ^[dynamic]string) -> (lv: Msl_Ptr_LV, ok: bool) {
	u := m.u
	steps := make([dynamic]Expr_Id, 0, 8, context.temp_allocator)
	cur := id
	root: Expr
	for cur != 0 {
		ce := u.exprs[cur]
		if ce.kind == .Buffer_Load {
			if u.syms[ce.sym].storage != .Push_Ptr {
				return {}, false
			}
			root = ce
			ok = true
			break
		}
		if ce.kind == .Field || ce.kind == .Index {
			append(&steps, cur)
			cur = ce.a
		} else {
			return {}, false
		}
	}
	if !ok {
		return {}, false
	}

	terms := make([dynamic]Expr_Id, 0, 4, context.temp_allocator)
	const_sum: i64 = 0
	collect_psb_add_terms(u, root.b, &terms, &const_sum)
	elem_idx: string
	if len(terms) == 0 {
		if const_sum >= 0 && const_sum <= i64(max(u32)) {
			elem_idx = fmt.aprintf("%du", u32(const_sum))
		} else if const_sum >= 0 {
			elem_idx = fmt.aprintf("%dul", u64(const_sum))
		} else {
			elem_idx = fmt.aprintf("(%dl)", const_sum)
		}
	} else if len(terms) == 1 && const_sum == 0 {
		etmp := msl_temp(m, T_UINT)
		append(pre, fmt.aprintf("(%s = uint(%s))", etmp, msl_expr(m, terms[0])))
		elem_idx = etmp
	} else {
		etmp := msl_temp_long(m)
		sb := strings.builder_make(context.temp_allocator)
		fmt.sbprintf(&sb, "(%s = (", etmp)
		for tid, i in terms {
			if i > 0 {
				strings.write_string(&sb, " + ")
			}
			fmt.sbprintf(&sb, "long(int(%s))", msl_expr(m, tid))
		}
		if const_sum > 0 {
			fmt.sbprintf(&sb, " + %dl", const_sum)
		} else if const_sum < 0 {
			fmt.sbprintf(&sb, " - %dl", -const_sum)
		}
		strings.write_string(&sb, "))")
		append(pre, strings.to_string(sb))
		elem_idx = etmp
	}

	cur_t := ty(u, root.type)
	ref := fmt.aprintf("u.ok_%s[%s]", u.syms[root.sym].name, elem_idx)
	if is_matrix(cur_t) && cur_t.cols == 3 && cur_t.rows == 3 {
		ref = fmt.aprintf("%s.c", ref)
	}
	swz: [4]u8
	swz_len := 0
	is_packed := true
	vec_ref := ""
	vec_idx := ""

	#reverse for step in steps {
		se := u.exprs[step]
		#partial switch se.kind {
		case .Field:
			if se.swizzle_len == 0 {
				fname := struct_fields(u, cur_t.strukt)[se.field].name
				ref = fmt.aprintf("%s.ok_%s", ref, fname)
				cur_t = ty(u, se.type)
				is_packed = true
				vec_ref = ""
				vec_idx = ""
			} else if is_scalar(cur_t) {
				swz = {}
				swz_len = int(se.swizzle_len) if se.swizzle_len > 1 else 0
			} else if se.swizzle_len == 1 {
				c := int(se.swizzle[0])
				comp := int(swz[c]) if swz_len > 0 else c
				vec_ref = ref
				vec_idx = fmt.aprintf("%du", comp)
				ref = fmt.aprintf("%s[%d]", ref, comp)
				swz_len = 0
				cur_t = scalar_of(cur_t)
				is_packed = true
			} else {
				if swz_len == 0 {
					swz = se.swizzle
				} else {
					composed: [4]u8
					for k in 0 ..< int(se.swizzle_len) {
						composed[k] = swz[se.swizzle[k]]
					}
					swz = composed
				}
				swz_len = int(se.swizzle_len)
			}
		case .Index:
			if swz_len > 0 && is_scalar(cur_t) {
				ix := u.exprs[se.b]
				if ix.kind != .Int_Lit && ix.kind != .Uint_Lit {
					append(pre, fmt.aprintf("(void)(%s)", msl_expr(m, se.b)))
				}
				swz_len = 0
			} else if swz_len > 0 {
				ix := u.exprs[se.b]
				idx_expr: string
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					c := clamp(int(ix.value), 0, swz_len - 1)
					idx_expr = fmt.aprintf("%du", u32(swz[c]))
				} else {
					ctmp := msl_ptr_clamped_index(m, se.b, swz_len, pre)
					mapped := fmt.aprintf("%du", swz[0])
					for k in 1 ..< swz_len {
						mapped = fmt.aprintf("(%s == %du ? %du : %s)", ctmp, k, swz[k], mapped)
					}
					mtmp := msl_temp(m, T_UINT)
					append(pre, fmt.aprintf("(%s = %s)", mtmp, mapped))
					idx_expr = mtmp
				}
				vec_ref = ref
				vec_idx = idx_expr
				ref = fmt.aprintf("%s[%s]", vec_ref, vec_idx)
				swz_len = 0
				cur_t = scalar_of(cur_t)
				is_packed = true
			} else {
				limit := int(cur_t.array) if cur_t.array > 0 else (int(cur_t.cols) if is_matrix(cur_t) else int(cur_t.rows))
				idx_s := msl_ptr_clamped_index(m, se.b, limit, pre)
				if is_vector(cur_t) {
					vec_ref = ref
					vec_idx = idx_s
					is_packed = true
				} else if is_matrix(cur_t) {
					is_packed = (cur_t.cols == 3 && cur_t.rows == 3)
					vec_ref = ""
					vec_idx = ""
				} else {
					is_packed = true
					vec_ref = ""
					vec_idx = ""
				}
				ref = fmt.aprintf("%s[%s]", ref, idx_s)
				cur_t = ty(u, se.type)
			}
		}
	}

	return {ref = ref, type = cur_t, swz = swz, swz_len = swz_len, is_packed = is_packed, vec_ref = vec_ref, vec_idx = vec_idx}, true
}

@(private)
msl_ptr_read :: proc(m: ^Msl, lv: Msl_Ptr_LV) -> string {
	val := msl_push_unpack(m, lv.ref, lv.type) if (lv.is_packed || !is_vector(lv.type)) else lv.ref
	if lv.swz_len == 0 {
		return val
	}
	if is_scalar(lv.type) {
		return fmt.aprintf("%s(%s)", msl_type(m, vec_type(lv.type.base, lv.swz_len)), val)
	}
	comps := "xyzw"
	b := strings.builder_make(context.temp_allocator)
	for k in 0 ..< lv.swz_len {
		strings.write_byte(&b, comps[lv.swz[k]])
	}
	return fmt.aprintf("(%s).%s", val, strings.to_string(b))
}

@(private)
msl_ptr_write_at :: proc(m: ^Msl, ref: string, t: Type, val_ref: string, post: ^[dynamic]string, is_packed := true) {
	u := m.u
	if t.array > 0 {
		et := elem_type(t)
		for k in 0 ..< int(t.array) {
			msl_ptr_write_at(m, fmt.aprintf("%s[%d]", ref, k), et, fmt.aprintf("%s[%d]", val_ref, k), post, true)
		}
		return
	}
	if t.base == .Struct {
		for f in struct_fields(u, t.strukt) {
			ft := ty(u, f.type)
			msl_ptr_write_at(m, fmt.aprintf("%s.ok_%s", ref, f.name), ft, fmt.aprintf("%s.ok_%s", val_ref, f.name), post, true)
		}
		return
	}
	if is_matrix(t) {
		if t.cols == 3 && t.rows == 3 {
			ct := column_type(t)
			for c in 0 ..< 3 {
				msl_ptr_write_at(m, fmt.aprintf("%s[%d]", ref, c), ct, fmt.aprintf("%s[%d]", val_ref, c), post, true)
			}
			return
		}
		append(post, fmt.aprintf("(%s = %s)", ref, val_ref))
		return
	}
	if is_vector(t) && is_packed {
		append(post, fmt.aprintf("(%s = packed_%s%d(%s))", ref, msl_scalar(t.base), t.rows, val_ref))
		return
	}
	append(post, fmt.aprintf("(%s = %s)", ref, val_ref))
}

@(private)
msl_ptr_write :: proc(m: ^Msl, lv: Msl_Ptr_LV, val_var: string, post: ^[dynamic]string) {
	if lv.swz_len == 0 || is_scalar(lv.type) {
		msl_ptr_write_at(m, lv.ref, lv.type, val_var, post, lv.is_packed)
		return
	}
	for k in 0 ..< lv.swz_len {
		append(post, fmt.aprintf("(%s[%d] = %s[%d])", lv.ref, lv.swz[k], val_var, k))
	}
}

@(private)
msl_buf_prepare :: proc(m: ^Msl, p: Buf_Path, pre: ^[dynamic]string) -> (buf_ptr, base_var: string) {
	u := m.u
	sym := u.syms[p.sym]
	buf_ptr = fmt.aprintf("oksl_buf_%s", sym.name)
	base_var = msl_temp(m, T_UINT)
	base_str := fmt.aprintf("uint(%s) * %du", msl_expr(m, p.elem_idx), p.stride_words)
	if p.word_off != 0 {
		base_str = fmt.aprintf("%s + %du", base_str, p.word_off)
	}
	append(pre, fmt.aprintf("(%s = %s)", base_var, base_str))
	for dyn in p.dyns {
		clamped := fmt.aprintf("uint(clamp(int(%s), 0, %d))", msl_expr(m, dyn.expr), dyn.limit - 1)
		if dyn.swz_len > 0 {
			ctmp := msl_temp(m, T_UINT)
			append(pre, fmt.aprintf("(%s = %s)", ctmp, clamped))
			mapped := fmt.aprintf("%du", dyn.swz[0])
			for k in 1 ..< dyn.limit {
				mapped = fmt.aprintf("(%s == %du ? %du : %s)", ctmp, k, dyn.swz[k], mapped)
			}
			clamped = mapped
		}
		if dyn.stride != 1 {
			clamped = fmt.aprintf("(%s * %du)", clamped, dyn.stride)
		}
		append(pre, fmt.aprintf("(%s += %s)", base_var, clamped))
	}
	return
}

@(private)
msl_buf_read_at :: proc(m: ^Msl, buf_ptr, base_var: string, t: Type, word: int) -> string {
	u := m.u
	if t.array > 0 {
		et := elem_type(t)
		step := buf_stride(u, et) / 4
		parts := make([dynamic]string, 0, int(t.array), context.temp_allocator)
		for k in 0 ..< int(t.array) {
			append(&parts, msl_buf_read_at(m, buf_ptr, base_var, et, word + k * step))
		}
		return fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(parts[:], ", "))
	}
	if t.base == .Struct {
		parts := make([dynamic]string, context.temp_allocator)
		for f, i in struct_fields(u, t.strukt) {
			ft := ty(u, f.type)
			off := buf_field_offset(u, t.strukt, i32(i))
			append(&parts, msl_buf_read_at(m, buf_ptr, base_var, ft, word + off / 4))
		}
		return fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(parts[:], ", "))
	}
	if is_matrix(t) {
		ct := column_type(t)
		step := odin_matrix_stride(t) / 4
		cols := make([dynamic]string, 0, int(t.cols), context.temp_allocator)
		for c in 0 ..< int(t.cols) {
			append(&cols, msl_buf_read_at(m, buf_ptr, base_var, ct, word + c * step))
		}
		return fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(cols[:], ", "))
	}
	comps := make([dynamic]string, context.temp_allocator)
	for i in 0 ..< int(t.rows) {
		ref := fmt.aprintf("%s[%du]", buf_ptr, word + i) if base_var == "" else fmt.aprintf("%s[%s + %du]", buf_ptr, base_var, word + i)
		#partial switch t.base {
		case .Float:
			append(&comps, fmt.aprintf("as_type<float>(%s)", ref))
		case .Int:
			append(&comps, fmt.aprintf("as_type<int>(%s)", ref))
		case:
			append(&comps, ref)
		}
	}
	if t.rows == 1 {
		return comps[0]
	}
	return fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(comps[:], ", "))
}

@(private)
msl_buf_read :: proc(m: ^Msl, p: Buf_Path, buf_ptr, base_var: string) -> string {
	if p.swz_len == 0 {
		return msl_buf_read_at(m, buf_ptr, base_var, p.type, 0)
	}
	sc := scalar_of(p.type)
	comps := make([dynamic]string, context.temp_allocator)
	for k in 0 ..< p.swz_len {
		append(&comps, msl_buf_read_at(m, buf_ptr, base_var, sc, int(p.swz[k])))
	}
	return fmt.aprintf("%s(%s)", msl_type(m, p.type), strings.join(comps[:], ", "))
}

@(private)
msl_buf_write_at :: proc(m: ^Msl, buf_ptr, base_var: string, t: Type, word: int, val_ref: string, post: ^[dynamic]string) {
	u := m.u
	if t.array > 0 {
		et := elem_type(t)
		step := buf_stride(u, et) / 4
		for k in 0 ..< int(t.array) {
			msl_buf_write_at(m, buf_ptr, base_var, et, word + k * step, fmt.aprintf("%s[%d]", val_ref, k), post)
		}
		return
	}
	if t.base == .Struct {
		for f, i in struct_fields(u, t.strukt) {
			ft := ty(u, f.type)
			off := buf_field_offset(u, t.strukt, i32(i))
			msl_buf_write_at(m, buf_ptr, base_var, ft, word + off / 4, fmt.aprintf("%s.ok_%s", val_ref, f.name), post)
		}
		return
	}
	if is_matrix(t) {
		ct := column_type(t)
		step := odin_matrix_stride(t) / 4
		for c in 0 ..< int(t.cols) {
			msl_buf_write_at(m, buf_ptr, base_var, ct, word + c * step, fmt.aprintf("%s[%d]", val_ref, c), post)
		}
		return
	}
	for i in 0 ..< int(t.rows) {
		comp := val_ref if t.rows == 1 else fmt.aprintf("%s[%d]", val_ref, i)
		bits := comp if t.base == .Uint else fmt.aprintf("as_type<uint>(%s)", comp)
		append(post, fmt.aprintf("(%s[%s + %du] = %s)", buf_ptr, base_var, word + i, bits))
	}
}

@(private)
msl_buf_write :: proc(m: ^Msl, p: Buf_Path, buf_ptr, base_var, val_var: string, post: ^[dynamic]string) {
	if p.swz_len == 0 {
		msl_buf_write_at(m, buf_ptr, base_var, p.type, 0, val_var, post)
		return
	}
	sc := scalar_of(p.type)
	for k in 0 ..< p.swz_len {
		msl_buf_write_at(m, buf_ptr, base_var, sc, int(p.swz[k]), fmt.aprintf("%s[%d]", val_var, k), post)
	}
}

@(private)
Sh_Dyn :: struct {
	expr:    Expr_Id,
	limit:   int,
	stride:  int,
	swz:     [4]u8,
	swz_len: int,
}

@(private)
Sh_Path :: struct {
	word_off: int,
	type:     Type,
	dyns:     [dynamic]Sh_Dyn,
	swz:      [4]u8,
	swz_len:  int,
}

@(private)
msl_sh_path :: proc(m: ^Msl, id: Expr_Id) -> (p: Sh_Path, ok: bool) {
	if m.sh_words == 0 {
		return {}, false
	}
	u := m.u
	steps := make([dynamic]Expr_Id, 0, 8, context.temp_allocator)
	cur := id
	root: Sym_Id
	for cur != 0 {
		ce := u.exprs[cur]
		if ce.kind == .Ident && ce.sym != 0 && u.syms[ce.sym].storage == .Shared {
			root = ce.sym
			ok = true
			break
		}
		if ce.kind == .Field || ce.kind == .Index {
			append(&steps, cur)
			cur = ce.a
		} else {
			return {}, false
		}
	}
	if !ok {
		return {}, false
	}
	p.word_off = m.sh_off[root]
	p.type = sym_type(u, root)
	p.dyns = make([dynamic]Sh_Dyn, 0, 4, context.temp_allocator)
	#reverse for step in steps {
		se := u.exprs[step]
		#partial switch se.kind {
		case .Field:
			if se.swizzle_len == 0 {
				fields := struct_fields(u, p.type.strukt)
				for i in 0 ..< int(se.field) {
					p.word_off += component_count(u, ty(u, fields[i].type))
				}
				p.type = ty(u, se.type)
			} else if is_scalar(p.type) {
				if se.swizzle_len > 1 {
					return {}, false
				}
				p.type = ty(u, se.type)
			} else if se.swizzle_len == 1 {
				c := int(se.swizzle[0])
				p.word_off += int(p.swz[c]) if p.swz_len > 0 else c
				p.swz_len = 0
				p.type = ty(u, se.type)
			} else {
				if p.swz_len == 0 {
					p.swz = se.swizzle
				} else {
					composed: [4]u8
					for k in 0 ..< int(se.swizzle_len) {
						composed[k] = p.swz[se.swizzle[k]]
					}
					p.swz = composed
				}
				p.swz_len = int(se.swizzle_len)
				p.type = ty(u, se.type)
			}
		case .Index:
			ix := u.exprs[se.b]
			if p.swz_len > 0 {
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					c := clamp(int(ix.value), 0, p.swz_len - 1)
					p.word_off += int(p.swz[c])
				} else {
					append(&p.dyns, Sh_Dyn{expr = se.b, limit = p.swz_len, stride = 1, swz = p.swz, swz_len = p.swz_len})
				}
				p.swz_len = 0
				p.type = ty(u, se.type)
			} else {
				rt := ty(u, se.type)
				stride := component_count(u, rt)
				limit := int(p.type.array) if is_array(p.type) else (int(p.type.cols) if is_matrix(p.type) else int(p.type.rows))
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					c := clamp(int(ix.value), 0, limit - 1)
					p.word_off += c * stride
				} else {
					append(&p.dyns, Sh_Dyn{expr = se.b, limit = limit, stride = stride})
				}
				p.type = rt
			}
		}
	}
	return p, true
}

@(private)
msl_sh_ref :: proc(base_var: string, word: int) -> string {
	if base_var == "" {
		return fmt.aprintf("oksl_sh[%du]", word)
	}
	if word == 0 {
		return fmt.aprintf("oksl_sh[%s]", base_var)
	}
	return fmt.aprintf("oksl_sh[%s + %du]", base_var, word)
}

@(private)
msl_sh_prepare :: proc(m: ^Msl, p: Sh_Path, pre: ^[dynamic]string) -> string {
	if len(p.dyns) == 0 {
		return ""
	}
	base_var := msl_temp(m, T_UINT)
	append(pre, fmt.aprintf("(%s = %du)", base_var, p.word_off))
	for d in p.dyns {
		clamped := fmt.aprintf("uint(clamp(int(%s), 0, %d))", msl_expr(m, d.expr), d.limit - 1)
		if d.swz_len > 0 {
			ctmp := msl_temp(m, T_UINT)
			append(pre, fmt.aprintf("(%s = %s)", ctmp, clamped))
			mapped := fmt.aprintf("%du", d.swz[0])
			for k in 1 ..< d.limit {
				mapped = fmt.aprintf("(%s == %du ? %du : %s)", ctmp, k, d.swz[k], mapped)
			}
			clamped = mapped
		} else if d.stride != 1 {
			clamped = fmt.aprintf("(%s * %du)", clamped, d.stride)
		}
		append(pre, fmt.aprintf("(%s += %s)", base_var, clamped))
	}
	return base_var
}

@(private)
msl_sh_read_at :: proc(m: ^Msl, base_var: string, t: Type, word: int) -> string {
	u := m.u
	if t.array > 0 {
		et := elem_type(t)
		ew := component_count(u, et)
		parts := make([dynamic]string, 0, int(t.array), context.temp_allocator)
		for i in 0 ..< int(t.array) {
			append(&parts, msl_sh_read_at(m, base_var, et, word + i * ew))
		}
		return fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(parts[:], ", "))
	}
	if t.base == .Struct {
		parts := make([dynamic]string, context.temp_allocator)
		off := 0
		for f in struct_fields(u, t.strukt) {
			ft := ty(u, f.type)
			append(&parts, msl_sh_read_at(m, base_var, ft, word + off))
			off += component_count(u, ft)
		}
		return fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(parts[:], ", "))
	}
	if is_matrix(t) {
		ct := column_type(t)
		cols := make([dynamic]string, 0, int(t.cols), context.temp_allocator)
		for c in 0 ..< int(t.cols) {
			append(&cols, msl_sh_read_at(m, base_var, ct, word + c * int(t.rows)))
		}
		return fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(cols[:], ", "))
	}
	comps := make([dynamic]string, 0, int(t.rows), context.temp_allocator)
	for i in 0 ..< int(t.rows) {
		ref := msl_sh_ref(base_var, word + i)
		#partial switch t.base {
		case .Float:
			append(&comps, fmt.aprintf("as_type<float>(%s)", ref))
		case .Int:
			append(&comps, fmt.aprintf("as_type<int>(%s)", ref))
		case .Bool:
			append(&comps, fmt.aprintf("(%s != 0u)", ref))
		case:
			append(&comps, ref)
		}
	}
	if t.rows == 1 {
		return comps[0]
	}
	return fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(comps[:], ", "))
}

@(private)
msl_sh_read :: proc(m: ^Msl, p: Sh_Path, base_var: string) -> string {
	base_off := 0 if base_var != "" else p.word_off
	if p.swz_len == 0 {
		return msl_sh_read_at(m, base_var, p.type, base_off)
	}
	sc := scalar_of(p.type)
	comps := make([dynamic]string, 0, p.swz_len, context.temp_allocator)
	for k in 0 ..< p.swz_len {
		append(&comps, msl_sh_read_at(m, base_var, sc, base_off + int(p.swz[k])))
	}
	return fmt.aprintf("%s(%s)", msl_type(m, p.type), strings.join(comps[:], ", "))
}

@(private)
msl_sh_write_at :: proc(m: ^Msl, base_var: string, t: Type, word: int, val_ref: string, post: ^[dynamic]string) {
	u := m.u
	if t.array > 0 {
		et := elem_type(t)
		ew := component_count(u, et)
		for i in 0 ..< int(t.array) {
			msl_sh_write_at(m, base_var, et, word + i * ew, fmt.aprintf("%s[%d]", val_ref, i), post)
		}
		return
	}
	if t.base == .Struct {
		off := 0
		for f in struct_fields(u, t.strukt) {
			ft := ty(u, f.type)
			msl_sh_write_at(m, base_var, ft, word + off, fmt.aprintf("%s.ok_%s", val_ref, f.name), post)
			off += component_count(u, ft)
		}
		return
	}
	if is_matrix(t) {
		ct := column_type(t)
		for c in 0 ..< int(t.cols) {
			msl_sh_write_at(m, base_var, ct, word + c * int(t.rows), fmt.aprintf("%s[%d]", val_ref, c), post)
		}
		return
	}
	for i in 0 ..< int(t.rows) {
		comp := val_ref if t.rows == 1 else fmt.aprintf("%s[%d]", val_ref, i)
		bits: string
		#partial switch t.base {
		case .Uint:
			bits = comp
		case .Bool:
			bits = fmt.aprintf("(%s ? 1u : 0u)", comp)
		case:
			bits = fmt.aprintf("as_type<uint>(%s)", comp)
		}
		append(post, fmt.aprintf("(%s = %s)", msl_sh_ref(base_var, word + i), bits))
	}
}

@(private)
msl_sh_write :: proc(m: ^Msl, p: Sh_Path, base_var, val_var: string, post: ^[dynamic]string) {
	base_off := 0 if base_var != "" else p.word_off
	if p.swz_len == 0 {
		msl_sh_write_at(m, base_var, p.type, base_off, val_var, post)
		return
	}
	sc := scalar_of(p.type)
	for k in 0 ..< p.swz_len {
		msl_sh_write_at(m, base_var, sc, base_off + int(p.swz[k]), fmt.aprintf("%s[%d]", val_var, k), post)
	}
}

// Broadcasts scalar expression text `s` to vector type `t`.
@(private)
splat_text :: proc(m: ^Msl, s: string, from, to: Type) -> string {
	if is_scalar(from) && is_vector(to) {
		return fmt.aprintf("%s(%s)", msl_type(m, with_base(to, from.base)), s)
	}
	return s
}

@(private)
wrap_pre :: proc(pre: []string, body: string) -> string {
	if len(pre) == 0 {
		return body
	}
	return fmt.aprintf("(%s, %s)", strings.join(pre, ", "), body)
}

@(private)
msl_expr :: proc(m: ^Msl, id: Expr_Id, discard := false) -> string {
	u := m.u
	e := u.exprs[id]
	t := ty(u, e.type)
	switch e.kind {
	case .None:
		return ""
	case .Buffer_Load:
		if u.syms[e.sym].storage == .Push_Ptr {
			pre := make([dynamic]string, context.temp_allocator)
			plv, _ := msl_ptr_prepare(m, id, &pre)
			return wrap_pre(pre[:], msl_ptr_read(m, plv))
		}
		n := u.syms[e.sym].name
		return fmt.aprintf("oksl_buffer_%s(oksl_buf_%s, uint(%s))", n, n, msl_expr(m, e.b))
	case .Int_Lit:
		return "(-2147483647 - 1)" if i32(e.value) == min(i32) else fmt.aprintf("%d", i32(e.value))
	case .Uint_Lit:
		return fmt.aprintf("%du", u32(e.value))
	case .Float_Lit:
		return msl_float(lit_f64(e))
	case .Bool_Lit:
		return "true" if e.value != 0 else "false"
	case .Ident:
		sym := u.syms[e.sym]
		switch sym.storage {
		case .Uniform, .Builtin_Uniform:
			return uniform_read(m, sym)
		case .Push_Field:
			return msl_push_read(m, sym)
		case .Global:
			return fmt.aprintf("g.ok_%s", sym.name)
		case .Stage_In:
			return fmt.aprintf("g.in_%s", sym.name)
		case .Stage_Out:
			return fmt.aprintf("g.out_%s", sym.name)
		case .Work_Group_Size:
			ls := m.c.local_size
			return fmt.aprintf("uint3(%du, %du, %du)", ls[0], ls[1], ls[2])
		case .Shared:
			sp, _ := msl_sh_path(m, id)
			return msl_sh_read(m, sp, "")
		case .Local, .Param, .Channel, .Buffer, .Storage_Image, .Push_Block, .Push_Ptr, .Push_Texture, .Push_Sampler, .Push_Image:
		}
		return fmt.aprintf("ok_%s", sym.name)
	case .Convert:
		return fmt.aprintf("%s(%s)", msl_type(m, t), msl_expr(m, e.a))
	case .Comma:
		return fmt.aprintf("(%s, %s)", msl_expr(m, e.a, true), msl_expr(m, e.b, discard))
	case .Length:
		at := expr_type(u, e.a)
		n := at.array if is_array(at) else (i32(at.cols) if is_matrix(at) else i32(at.rows))
		return fmt.aprintf("%d", n)
	case .Unary:
		a := msl_expr(m, e.a)
		#partial switch e.op {
		case .Minus:
			if is_matrix(t) {
				return fmt.aprintf("(%s * -1.0f)", a)
			}
			return fmt.aprintf("(-%s)", a)
		case .Bang:
			return fmt.aprintf("(!%s)", a)
		case .Tilde:
			return fmt.aprintf("(~%s)", a)
		}
		return a
	case .Pre_Inc, .Pre_Dec, .Post_Inc, .Post_Dec:
		parts := make([dynamic]string, context.temp_allocator)
		if plv, is_ptr := msl_ptr_prepare(m, e.a, &parts); is_ptr {
			old_var := msl_temp(m, t)
			new_var := msl_temp(m, t)
			append(&parts, fmt.aprintf("(%s = %s)", old_var, msl_ptr_read(m, plv)))
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			one := "1.0f" if t.base == .Float else ("1u" if t.base == .Uint else "1")
			append(&parts, fmt.aprintf("(%s = %s %s %s)", new_var, old_var, "+" if inc else "-", one))
			msl_ptr_write(m, plv, new_var, &parts)
			append(&parts, new_var if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		if bp, is_buf := buf_path(u, e.a); is_buf {
			buf_ptr, base_var := msl_buf_prepare(m, bp, &parts)
			old_var := msl_temp(m, t)
			new_var := msl_temp(m, t)
			append(&parts, fmt.aprintf("(%s = %s)", old_var, msl_buf_read(m, bp, buf_ptr, base_var)))
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			one := "1.0f" if t.base == .Float else ("1u" if t.base == .Uint else "1")
			append(&parts, fmt.aprintf("(%s = %s %s %s)", new_var, old_var, "+" if inc else "-", one))
			msl_buf_write(m, bp, buf_ptr, base_var, new_var, &parts)
			append(&parts, new_var if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		if sp, is_sh := msl_sh_path(m, e.a); is_sh {
			base_var := msl_sh_prepare(m, sp, &parts)
			old_var := msl_temp(m, t)
			new_var := msl_temp(m, t)
			append(&parts, fmt.aprintf("(%s = %s)", old_var, msl_sh_read(m, sp, base_var)))
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			one := "1.0f" if t.base == .Float else ("1u" if t.base == .Uint else "1")
			append(&parts, fmt.aprintf("(%s = %s %s %s)", new_var, old_var, "+" if inc else "-", one))
			msl_sh_write(m, sp, base_var, new_var, &parts)
			append(&parts, new_var if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		#partial switch e.kind {
		case .Pre_Inc:
			return fmt.aprintf("(++%s)", msl_expr(m, e.a))
		case .Pre_Dec:
			return fmt.aprintf("(--%s)", msl_expr(m, e.a))
		case .Post_Inc:
			return fmt.aprintf("(%s++)", msl_expr(m, e.a))
		}
		return fmt.aprintf("(%s--)", msl_expr(m, e.a))
	case .Binary:
		if e.op != .And_And && e.op != .Or_Or && (may_write(u, e.a) || may_write(u, e.b)) {
			ta, tb := expr_type(u, e.a), expr_type(u, e.b)
			la := msl_temp(m, ta)
			lb := msl_temp(m, tb)
			sa := fmt.aprintf("(%s = %s)", la, msl_expr(m, e.a))
			sb := fmt.aprintf("(%s = %s)", lb, msl_expr(m, e.b))
			return fmt.aprintf("(%s, %s, %s)", sa, sb, msl_binary(m, e.op, la, ta, lb, tb))
		}
		return msl_binary(m, e.op, msl_expr(m, e.a), expr_type(u, e.a), msl_expr(m, e.b), expr_type(u, e.b))
	case .Assign:
		parts := make([dynamic]string, context.temp_allocator)
		if plv, is_ptr := msl_ptr_prepare(m, e.a, &parts); is_ptr {
			rhs := msl_expr(m, e.b)
			val_var := msl_temp(m, t)
			if e.op == .Eq {
				append(&parts, fmt.aprintf("(%s = %s)", val_var, rhs))
			} else {
				ta, tb := expr_type(u, e.a), expr_type(u, e.b)
				rhs_var := msl_temp(m, tb)
				append(&parts, fmt.aprintf("(%s = %s)", rhs_var, rhs))
				old_expr := msl_ptr_read(m, plv)
				append(&parts, fmt.aprintf("(%s = %s)", val_var, msl_binary(m, compound_op(e.op), old_expr, ta, rhs_var, tb)))
			}
			msl_ptr_write(m, plv, val_var, &parts)
			append(&parts, val_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		if bp, is_buf := buf_path(u, e.a); is_buf {
			buf_ptr, base_var := msl_buf_prepare(m, bp, &parts)
			rhs := msl_expr(m, e.b)
			val_var := msl_temp(m, t)
			if e.op == .Eq {
				append(&parts, fmt.aprintf("(%s = %s)", val_var, rhs))
			} else {
				ta, tb := expr_type(u, e.a), expr_type(u, e.b)
				rhs_var := msl_temp(m, tb)
				append(&parts, fmt.aprintf("(%s = %s)", rhs_var, rhs))
				old_expr := msl_buf_read(m, bp, buf_ptr, base_var)
				append(&parts, fmt.aprintf("(%s = %s)", val_var, msl_binary(m, compound_op(e.op), old_expr, ta, rhs_var, tb)))
			}
			msl_buf_write(m, bp, buf_ptr, base_var, val_var, &parts)
			append(&parts, val_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		if sp, is_sh := msl_sh_path(m, e.a); is_sh {
			base_var := msl_sh_prepare(m, sp, &parts)
			rhs := msl_expr(m, e.b)
			val_var := msl_temp(m, t)
			if e.op == .Eq {
				append(&parts, fmt.aprintf("(%s = %s)", val_var, rhs))
			} else {
				ta, tb := expr_type(u, e.a), expr_type(u, e.b)
				rhs_var := msl_temp(m, tb)
				append(&parts, fmt.aprintf("(%s = %s)", rhs_var, rhs))
				old_expr := msl_sh_read(m, sp, base_var)
				append(&parts, fmt.aprintf("(%s = %s)", val_var, msl_binary(m, compound_op(e.op), old_expr, ta, rhs_var, tb)))
			}
			msl_sh_write(m, sp, base_var, val_var, &parts)
			append(&parts, val_var)
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		if may_write(u, e.b) || may_write(u, e.a) {
			lv := msl_lvalue(m, e.a, &parts)
			ta, tb := expr_type(u, e.a), expr_type(u, e.b)
			rhs_var := msl_temp(m, tb)
			append(&parts, fmt.aprintf("(%s = %s)", rhs_var, msl_expr(m, e.b)))
			if e.op == .Eq {
				append(&parts, fmt.aprintf("(%s = %s)", lv, rhs_var))
				append(&parts, rhs_var)
			} else {
				val_var := msl_temp(m, t)
				append(&parts, fmt.aprintf("(%s = %s)", val_var, msl_binary(m, compound_op(e.op), lv, ta, rhs_var, tb)))
				append(&parts, fmt.aprintf("(%s = %s)", lv, val_var))
				append(&parts, val_var)
			}
			return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
		}
		lhs := msl_expr(m, e.a)
		rhs := msl_expr(m, e.b)
		if e.op == .Eq {
			return fmt.aprintf("(%s = %s)", lhs, rhs)
		}
		ta, tb := expr_type(u, e.a), expr_type(u, e.b)
		op := compound_op(e.op)
		if is_matrix(ta) && (op != .Star || is_scalar(tb)) && !(op == .Star && is_scalar(tb)) || (is_vector(ta) && is_matrix(tb)) {
			// No compound form in Metal: spell out the operation.
			return fmt.aprintf("(%s = %s)", lhs, msl_binary(m, op, lhs, ta, rhs, tb))
		}
		return fmt.aprintf("(%s %s= %s)", lhs, token_text(op), rhs)
	case .Ternary:
		if t == T_VOID {
			return fmt.aprintf("(%s ? (void)%s : (void)%s)", msl_expr(m, e.a), msl_expr(m, e.b, true), msl_expr(m, e.c, true))
		}
		return fmt.aprintf("(%s ? %s : %s)", msl_expr(m, e.a), msl_expr(m, e.b, discard), msl_expr(m, e.c, discard))
	case .Index:
		if sp, is_sh := msl_sh_path(m, id); is_sh {
			pre := make([dynamic]string, context.temp_allocator)
			base_var := msl_sh_prepare(m, sp, &pre)
			return wrap_pre(pre[:], msl_sh_read(m, sp, base_var))
		}
		pre_ptr := make([dynamic]string, context.temp_allocator)
		if plv, is_ptr := msl_ptr_prepare(m, id, &pre_ptr); is_ptr {
			return wrap_pre(pre_ptr[:], msl_ptr_read(m, plv))
		}
		a := u.exprs[e.a]
		if a.kind == .Ident && a.sym != 0 {
			sym := u.syms[a.sym]
			if (sym.storage == .Uniform || sym.storage == .Builtin_Uniform) && ty(u, sym.type).array > 0 {
				at := ty(u, sym.type)
				ix := u.exprs[e.b]
				if m.c.push.fixed_rule && (ix.kind == .Int_Lit || ix.kind == .Uint_Lit) {
					return uniform_read(m, sym, "", clamp(int(ix.value), 0, int(at.array) - 1))
				}
				return uniform_read(m, sym, msl_expr(m, e.b))
			}
			if sym.storage == .Push_Field && ty(u, sym.type).array > 0 {
				return msl_push_unpack(m, fmt.aprintf("u.ok_%s[%s]", sym.name, msl_expr(m, e.b)), elem_type(ty(u, sym.type)))
			}
		}
		if may_write(u, e.a) || may_write(u, e.b) {
			if addressable(u, e.a) {
				pre := make([dynamic]string, context.temp_allocator)
				lv := msl_lvalue(m, id, &pre)
				return wrap_pre(pre[:], lv)
			}
			ta, tb := expr_type(u, e.a), expr_type(u, e.b)
			la, lb := msl_temp(m, ta), msl_temp(m, tb)
			sa := fmt.aprintf("(%s = %s)", la, msl_expr(m, e.a))
			sb := fmt.aprintf("(%s = %s)", lb, msl_expr(m, e.b))
			return fmt.aprintf("(%s, %s, %s[%s])", sa, sb, la, lb)
		}
		return fmt.aprintf("%s[%s]", msl_expr(m, e.a), msl_expr(m, e.b))
	case .Field:
		if sp, is_sh := msl_sh_path(m, id); is_sh {
			pre := make([dynamic]string, context.temp_allocator)
			base_var := msl_sh_prepare(m, sp, &pre)
			return wrap_pre(pre[:], msl_sh_read(m, sp, base_var))
		}
		pre_ptr := make([dynamic]string, context.temp_allocator)
		if plv, is_ptr := msl_ptr_prepare(m, id, &pre_ptr); is_ptr {
			return wrap_pre(pre_ptr[:], msl_ptr_read(m, plv))
		}
		return msl_field(m, id, msl_expr(m, e.a))
	case .Call:
		switch e.call {
		case .User:
			return msl_user_call(m, id)
		case .Builtin:
			return msl_builtin(m, id, discard)
		case .Constructor:
			return msl_constructor(m, id)
		case .None:
		}
	}
	return ""
}

@(private)
msl_binary :: proc(m: ^Msl, op: Token_Kind, a: string, ta: Type, b: string, tb: Type) -> string {
	#partial switch op {
	case .Xor_Xor:
		return fmt.aprintf("(%s != %s)", a, b)
	case .Eq_Eq, .Not_Eq:
		eq := op == .Eq_Eq
		if is_matrix(ta) {
			return fmt.aprintf("(%soksl_meq(%s, %s))", "" if eq else "!", a, b)
		}
		if is_vector(ta) {
			return fmt.aprintf("%s(%s %s %s)", "all" if eq else "any", a, "==" if eq else "!=", b)
		}
	case .Plus, .Minus, .Slash:
		if is_matrix(ta) || is_matrix(tb) {
			switch {
			case is_matrix(ta) && is_matrix(tb):
				if op == .Slash {
					return fmt.aprintf("oksl_comp_div(%s, %s)", a, b)
				}
			case is_matrix(ta):
				name := "oksl_add_s" if op == .Plus else ("oksl_sub_s" if op == .Minus else "oksl_div_s")
				return fmt.aprintf("%s(%s, %s)", name, a, b)
			case:
				#partial switch op {
				case .Plus:
					return fmt.aprintf("oksl_add_s(%s, %s)", b, a)
				case .Minus:
					return fmt.aprintf("oksl_s_sub(%s, %s)", a, b)
				case:
					return fmt.aprintf("oksl_s_div(%s, %s)", a, b)
				}
			}
		}
	}
	return fmt.aprintf("(%s %s %s)", a, token_text(op), b)
}

@(private)
msl_temp :: proc(m: ^Msl, t: Type, is_volatile := false) -> string {
	tmp := fmt.aprintf("_t%d", m.temp_id)
	m.temp_id += 1
	if is_volatile {
		fmt.sbprintf(&m.fn_vars, "\tvolatile %s %s;\n", msl_type(m, t), tmp)
	} else {
		fmt.sbprintf(&m.fn_vars, "\t%s %s = {{}};\n", msl_type(m, t), tmp)
	}
	return tmp
}

@(private)
msl_temp_long :: proc(m: ^Msl) -> string {
	tmp := fmt.aprintf("_t%d", m.temp_id)
	m.temp_id += 1
	fmt.sbprintf(&m.fn_vars, "\tlong %s = {{}};\n", tmp)
	return tmp
}

// Field or swizzle `id` applied to `base`, its operand already emitted.
@(private)
msl_field :: proc(m: ^Msl, id: Expr_Id, base: string) -> string {
	u := m.u
	e := u.exprs[id]
	at := expr_type(u, e.a)
	if e.swizzle_len == 0 {
		return fmt.aprintf("%s.ok_%s", base, struct_fields(u, at.strukt)[e.field].name)
	}
	if is_scalar(at) {
		if e.swizzle_len == 1 {
			return base
		}
		return fmt.aprintf("%s(%s)", msl_type(m, ty(u, e.type)), base)
	}
	comps := "xyzw"
	b := strings.builder_make(context.temp_allocator)
	for i in 0 ..< int(e.swizzle_len) {
		strings.write_byte(&b, comps[e.swizzle[i]])
	}
	return fmt.aprintf("%s.%s", base, strings.to_string(b))
}

// An out/inout argument with its dynamic indices captured into `pre`, so
// copying it in and back evaluates them once, before the call.
@(private)
msl_lvalue :: proc(m: ^Msl, id: Expr_Id, pre: ^[dynamic]string) -> string {
	u := m.u
	e := u.exprs[id]
	#partial switch e.kind {
	case .Index:
		a := u.exprs[e.a]
		if a.kind == .Ident && a.sym != 0 {
			sym := u.syms[a.sym]
			if (sym.storage == .Uniform || sym.storage == .Builtin_Uniform) && ty(u, sym.type).array > 0 {
				ix := u.exprs[e.b]
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					return uniform_read(m, sym, msl_expr(m, e.b))
				}
				idx := msl_temp(m, expr_type(u, e.b))
				append(pre, fmt.aprintf("(%s = %s)", idx, msl_expr(m, e.b)))
				return uniform_read(m, sym, idx)
			}
			if sym.storage == .Push_Field && ty(u, sym.type).array > 0 {
				ix := u.exprs[e.b]
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					return msl_push_unpack(m, fmt.aprintf("u.ok_%s[%s]", sym.name, msl_expr(m, e.b)), elem_type(ty(u, sym.type)))
				}
				idx := msl_temp(m, expr_type(u, e.b))
				append(pre, fmt.aprintf("(%s = %s)", idx, msl_expr(m, e.b)))
				return msl_push_unpack(m, fmt.aprintf("u.ok_%s[%s]", sym.name, idx), elem_type(ty(u, sym.type)))
			}
		}
		base := msl_lvalue(m, e.a, pre)
		ix := u.exprs[e.b]
		if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
			return fmt.aprintf("%s[%s]", base, msl_expr(m, e.b))
		}
		idx := msl_temp(m, expr_type(u, e.b))
		append(pre, fmt.aprintf("(%s = %s)", idx, msl_expr(m, e.b)))
		return fmt.aprintf("%s[%s]", base, idx)
	case .Field:
		return msl_field(m, id, msl_lvalue(m, e.a, pre))
	}
	return msl_expr(m, id)
}

// Out and inout arguments pass through temporaries, as in SPIR-V: zeroed
// (out) or copied in (inout) before the call and copied back after it, so
// Metal never binds a reference to a swizzle or to storage the callee also
// reaches.
@(private)
msl_user_call :: proc(m: ^Msl, id: Expr_Id) -> string {
	u := m.u
	f := u.exprs[id].func
	ps := fparams(u, f)
	args := args_of(u, id)
	pre := make([dynamic]string, context.temp_allocator)
	post := make([dynamic]string, context.temp_allocator)
	stage_in := false
	for a in args {
		if may_write(u, a) {
			stage_in = true
			break
		}
	}
	b := strings.builder_make()
	fmt.sbprintf(&b, "ok_%s(", u.funcs[f].name)
	for a, i in args {
		if i > 0 {
			strings.write_string(&b, ", ")
		}
		at_arg := expr_type(u, a)
		if is_handle(at_arg) {
			strings.write_string(&b, msl_handle_u32(m, a))
			continue
		}
		if at_arg.base == .Sampler {
			if u.layout == .Oplat {
				tex, smp := msl_oplat_channel_u32(m, a)
				fmt.sbprintf(&b, "%s, %s", tex, smp)
			} else {
				tex, smp := msl_sampler(m, a)
				fmt.sbprintf(&b, "%s, %s", tex, smp)
			}
			continue
		}
		if at_arg.base == .Image {
			strings.write_string(&b, msl_image(m, a))
			continue
		}
		if ps[i].qual == .In {
			if stage_in {
				tmp := msl_temp(m, expr_type(u, a))
				append(&pre, fmt.aprintf("(%s = %s)", tmp, msl_expr(m, a)))
				strings.write_string(&b, tmp)
			} else {
				strings.write_string(&b, msl_expr(m, a))
			}
			continue
		}
		pt := ty(u, ps[i].type)
		if plv, is_ptr := msl_ptr_prepare(m, a, &pre); is_ptr {
			tmp := msl_temp(m, pt)
			if ps[i].qual == .Inout {
				append(&pre, fmt.aprintf("(%s = %s)", tmp, msl_ptr_read(m, plv)))
			} else {
				append(&pre, fmt.aprintf("(%s = %s{{}})", tmp, msl_type(m, pt)))
			}
			msl_ptr_write(m, plv, tmp, &post)
			strings.write_string(&b, tmp)
			continue
		}
		if bp, is_buf := buf_path(u, a); is_buf {
			buf_ptr, base_var := msl_buf_prepare(m, bp, &pre)
			tmp := msl_temp(m, pt)
			if ps[i].qual == .Inout {
				append(&pre, fmt.aprintf("(%s = %s)", tmp, msl_buf_read(m, bp, buf_ptr, base_var)))
			} else {
				append(&pre, fmt.aprintf("(%s = %s{{}})", tmp, msl_type(m, pt)))
			}
			msl_buf_write(m, bp, buf_ptr, base_var, tmp, &post)
			strings.write_string(&b, tmp)
			continue
		}
		if sp, is_sh := msl_sh_path(m, a); is_sh {
			base_var := msl_sh_prepare(m, sp, &pre)
			tmp := msl_temp(m, pt)
			if ps[i].qual == .Inout {
				append(&pre, fmt.aprintf("(%s = %s)", tmp, msl_sh_read(m, sp, base_var)))
			} else {
				append(&pre, fmt.aprintf("(%s = %s{{}})", tmp, msl_type(m, pt)))
			}
			msl_sh_write(m, sp, base_var, tmp, &post)
			strings.write_string(&b, tmp)
			continue
		}
		lv := msl_lvalue(m, a, &pre)
		tmp := msl_temp(m, pt)
		if ps[i].qual == .Inout {
			append(&pre, fmt.aprintf("(%s = %s)", tmp, lv))
		} else {
			// Review: zeroed on every call, as the CPU and SPIR-V do; without
			// it a call in a loop sees the previous call's value wherever the
			// callee leaves its out parameter unwritten.
			append(&pre, fmt.aprintf("(%s = %s{{}})", tmp, msl_type(m, pt)))
		}
		append(&post, fmt.aprintf("(%s = %s)", lv, tmp))
		strings.write_string(&b, tmp)
	}
	if len(args) > 0 {
		strings.write_string(&b, ", ")
	}
	fmt.sbprintf(&b, "%s)", m.args)
	call := strings.to_string(b)
	if len(pre) == 0 && len(post) == 0 {
		return call
	}
	parts := make([dynamic]string, context.temp_allocator)
	append(&parts, ..pre[:])
	ret_t := ty(u, u.funcs[f].ret)
	if ret_t != T_VOID {
		rt := msl_temp(m, ret_t)
		append(&parts, fmt.aprintf("(%s = %s)", rt, call))
		append(&parts, ..post[:])
		append(&parts, rt)
	} else {
		append(&parts, call)
		append(&parts, ..post[:])
	}
	return fmt.aprintf("(%s)", strings.join(parts[:], ", "))
}

@(private)
msl_constructor :: proc(m: ^Msl, id: Expr_Id) -> string {
	u := m.u
	t := expr_type(u, id)
	args := args_of(u, id)
	pre := make([dynamic]string, context.temp_allocator)
	need_seq := false
	if len(args) > 1 {
		for a in args {
			if may_write(u, a) {
				need_seq = true
				break
			}
		}
	}
	texts := make([]string, len(args), context.temp_allocator)
	for a, i in args {
		s := msl_expr(m, a)
		if need_seq {
			tmp := msl_temp(m, expr_type(u, a))
			append(&pre, fmt.aprintf("(%s = %s)", tmp, s))
			s = tmp
		}
		texts[i] = s
	}
	if t.array > 0 || t.base == .Struct {
		return wrap_pre(pre[:], fmt.aprintf("%s{{%s}}", msl_type(m, t), strings.join(texts, ", ")))
	}
	if len(args) == 1 {
		at := expr_type(u, args[0])
		switch {
		case is_matrix(t) && is_matrix(at):
			if t == at {
				return wrap_pre(pre[:], texts[0])
			}
			return wrap_pre(pre[:], fmt.aprintf("oksl_resize<%d, %d>(%s)", t.cols, t.rows, texts[0]))
		case is_matrix(t) && is_scalar(at):
			return wrap_pre(pre[:], fmt.aprintf("oksl_diag<%d, %d>(float(%s))", t.cols, t.rows, texts[0]))
		case is_scalar(at) || is_scalar(t):
			if is_scalar(t) && !is_scalar(at) {
				// The first component.
				first := fmt.aprintf("%s[0]", texts[0]) if is_vector(at) else fmt.aprintf("%s[0][0]", texts[0])
				return wrap_pre(pre[:], fmt.aprintf("%s(%s)", msl_type(m, t), first))
			}
			return wrap_pre(pre[:], fmt.aprintf("%s(%s)", msl_type(m, t), texts[0]))
		case is_vector(t) && is_vector(at):
			if at.rows > t.rows {
				comps := "xyzw"
				return wrap_pre(pre[:], fmt.aprintf("%s(%s.%s)", msl_type(m, t), texts[0], comps[:t.rows]))
			}
			return wrap_pre(pre[:], fmt.aprintf("%s(%s)", msl_type(m, t), texts[0]))
		}
	}
	// Vector of scalars and vectors: Metal flattens like GLSL once each
	// argument has the target's base. Anything with a matrix, or a matrix
	// built from components, goes through a helper.
	native := is_vector(t)
	for a in args {
		if is_matrix(expr_type(u, a)) {
			native = false
		}
	}
	if native {
		b := strings.builder_make()
		fmt.sbprintf(&b, "%s(", msl_type(m, t))
		for a, i in args {
			if i > 0 {
				strings.write_string(&b, ", ")
			}
			at := expr_type(u, a)
			if at.base != t.base {
				fmt.sbprintf(&b, "%s(%s)", msl_type(m, with_base(at, t.base)), texts[i])
			} else {
				strings.write_string(&b, texts[i])
			}
		}
		strings.write_string(&b, ")")
		return wrap_pre(pre[:], strings.to_string(b))
	}
	return wrap_pre(pre[:], fmt.aprintf("%s(%s)", ctor_helper(m, t, args), strings.join(texts, ", ")))
}

// A helper building `t` from the given argument types component by
// component.
@(private)
ctor_helper :: proc(m: ^Msl, t: Type, args: []Expr_Id) -> string {
	u := m.u
	key_b := strings.builder_make(context.temp_allocator)
	strings.write_string(&key_b, msl_type(m, t))
	for a in args {
		fmt.sbprintf(&key_b, "|%s", msl_type(m, expr_type(u, a)))
	}
	key := strings.to_string(key_b)
	if name, ok := m.ctor_helpers[key]; ok {
		return name
	}
	name := fmt.aprintf("oksl_ctor%d", len(m.ctor_helpers))
	m.ctor_helpers[strings.clone(key)] = name
	comps := make([dynamic]string, context.temp_allocator)
	sig := make([dynamic]string, context.temp_allocator)
	sb := msl_scalar(t.base)
	for a, i in args {
		at := expr_type(u, a)
		append(&sig, fmt.aprintf("%s a%d", msl_type(m, at), i))
		switch {
		case is_scalar(at):
			append(&comps, fmt.aprintf("%s(a%d)", sb, i))
		case is_vector(at):
			for k in 0 ..< int(at.rows) {
				append(&comps, fmt.aprintf("%s(a%d[%d])", sb, i, k))
			}
		case:
			for c in 0 ..< int(at.cols) {
				for r in 0 ..< int(at.rows) {
					append(&comps, fmt.aprintf("%s(a%d[%d][%d])", sb, i, c, r))
				}
			}
		}
	}
	body: string
	if is_vector(t) {
		body = fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(comps[:int(t.rows)], ", "))
	} else {
		cols := make([dynamic]string, context.temp_allocator)
		for c in 0 ..< int(t.cols) {
			append(&cols, fmt.aprintf("float%d(%s)", t.rows, strings.join(comps[c * int(t.rows):(c + 1) * int(t.rows)], ", ")))
		}
		body = fmt.aprintf("%s(%s)", msl_type(m, t), strings.join(cols[:], ", "))
	}
	fmt.sbprintf(&m.helpers, "inline %s %s(%s) {{ return %s; }}\n", msl_type(m, t), name, strings.join(sig[:], ", "), body)
	return name
}

@(private)
msl_builtin :: proc(m: ^Msl, id: Expr_Id, discard := false) -> string {
	u := m.u
	e := u.exprs[id]
	b := e.builtin
	t := ty(u, e.type)
	args := args_of(u, id)
	if is_barrier_builtin(b) {
		if u.stage != .Compute {
			return "((void)0)"
		}
		#partial switch b {
		case .Barrier, .Memory_Barrier_Shared:
			return "threadgroup_barrier(mem_flags::mem_threadgroup)"
		case .Memory_Barrier_Buffer:
			return "threadgroup_barrier(mem_flags::mem_device)"
		case .Memory_Barrier_Image:
			return "threadgroup_barrier(mem_flags::mem_texture)"
		case .Memory_Barrier, .Group_Memory_Barrier:
			return "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture)"
		}
	}
	if is_atomic_builtin(b) {
		return msl_atomic(m, id, discard)
	}
	pre := make([dynamic]string, context.temp_allocator)
	need_seq := b == .Image_Store
	if !need_seq && len(args) > 1 {
		for x in args {
			if may_write(u, x) {
				need_seq = true
				break
			}
		}
	}
	a := make([]string, len(args), context.temp_allocator)
	for x, i in args {
		at := expr_type(u, x)
		if at.base != .Sampler && at.base != .Image && !is_handle(at) {
			s := msl_expr(m, x)
			if need_seq {
				tmp := msl_temp(m, at)
				append(&pre, fmt.aprintf("(%s = %s)", tmp, s))
				s = tmp
			}
			a[i] = s
		}
		if i in BUILTINS[b].broadcast {
			a[i] = splat_text(m, a[i], at, t)
		}
	}
	if k := pow_int_exponent(u, args) if b == .Pow else 0; k != 0 {
		if !m.has_powi {
			m.has_powi = true
			strings.write_string(&m.helpers, "template<int N, typename T> inline T oksl_powi(T x) { T r = x; for (int i = 1; i < N; i++) { r = r * x; } return r; }\n")
		}
		return wrap_pre(pre[:], fmt.aprintf("oksl_powi<%d>(%s)", k, a[0]))
	}
	if form := MSL_BUILTINS[b]; form != "" {
		if strings.contains_rune(form, '%') {
			vals := make([]any, len(a), context.temp_allocator)
			for &v, i in vals {
				v = a[i]
			}
			return wrap_pre(pre[:], fmt.aprintf(form, ..vals))
		}
		return wrap_pre(pre[:], fmt.aprintf("%s(%s)", form, strings.join(a, ", ")))
	}
	#partial switch b {
	case .Dot:
		if is_scalar(expr_type(u, args[0])) {
			return wrap_pre(pre[:], fmt.aprintf("(%s * %s)", a[0], a[1]))
		}
		return wrap_pre(pre[:], fmt.aprintf("dot(%s, %s)", a[0], a[1]))
	case .Float_Bits_To_Int, .Float_Bits_To_Uint, .Int_Bits_To_Float, .Uint_Bits_To_Float:
		return wrap_pre(pre[:], fmt.aprintf("as_type<%s>(%s)", msl_type(m, t), a[0]))
	case .Texture_Lod, .Texture, .Texture_Grad:
		t0 := expr_type(u, args[0])
		arrayed := t0 == T_SAMPLER_ARRAY || t0 == T_TEXTURE_2D_ARRAY
		tex, smp: string
		uv_i := 1
		if u.layout == .Oplat {
			if t0.base == .Texture {
				tex = msl_oplat_tex_ref(msl_handle_u32(m, args[0]), arrayed)
				smp = msl_oplat_smp_ref(msl_handle_u32(m, args[1]))
				uv_i = 2
			} else {
				th, sh := msl_oplat_channel_u32(m, args[0])
				tex = msl_oplat_tex_ref(th, arrayed)
				smp = msl_oplat_smp_ref(sh)
			}
		} else {
			tex, smp = msl_sampler(m, args[0])
		}
		if arrayed {
			extra := fmt.aprintf(", %s, %s", a[uv_i + 1], a[uv_i + 2]) if b == .Texture_Grad else fmt.aprintf(", %s", a[uv_i + 1])
			return wrap_pre(pre[:], fmt.aprintf("%s(%s, %s, %s%s)", msl_array_helper(m, b), tex, smp, a[uv_i], extra))
		}
		#partial switch b {
		case .Texture_Lod:
			return wrap_pre(pre[:], fmt.aprintf("%s.sample(%s, %s, level(%s))", tex, smp, a[uv_i], a[uv_i + 1]))
		case .Texture:
			return wrap_pre(pre[:], fmt.aprintf("%s.sample(%s, %s, bias(%s))", tex, smp, a[uv_i], a[uv_i + 1]))
		}
		return wrap_pre(pre[:], fmt.aprintf("%s.sample(%s, %s, gradient2d(%s, %s))", tex, smp, a[uv_i], a[uv_i + 1], a[uv_i + 2]))
	case .Texel_Fetch:
		t0 := expr_type(u, args[0])
		arrayed := t0 == T_SAMPLER_ARRAY || t0 == T_TEXTURE_2D_ARRAY
		tex: string
		if u.layout == .Oplat {
			th: string
			if t0.base == .Texture {
				th = msl_handle_u32(m, args[0])
			} else {
				th, _ = msl_oplat_channel_u32(m, args[0])
			}
			tex = msl_oplat_tex_ref(th, arrayed)
		} else {
			tex, _ = msl_sampler(m, args[0])
		}
		k := Msl_Fetch.Array if arrayed else (.Flip if PROFILE_RULES[u.profile].flip_y else .Plain)
		return wrap_pre(pre[:], fmt.aprintf("%s(%s, %s, uint(%s))", msl_fetch_helper(m, k), tex, a[1], a[2]))
	case .Texture_Size:
		t0 := expr_type(u, args[0])
		arrayed := t0 == T_SAMPLER_ARRAY || t0 == T_TEXTURE_2D_ARRAY
		tex: string
		if u.layout == .Oplat {
			th: string
			if t0.base == .Texture {
				th = msl_handle_u32(m, args[0])
			} else {
				th, _ = msl_oplat_channel_u32(m, args[0])
			}
			tex = msl_oplat_tex_ref(th, arrayed)
		} else {
			tex, _ = msl_sampler(m, args[0])
		}
		if arrayed {
			return wrap_pre(pre[:], fmt.aprintf("int3(%s.get_width(uint(%s)), %s.get_height(uint(%s)), %s.get_array_size())", tex, a[1], tex, a[1], tex))
		}
		return wrap_pre(pre[:], fmt.aprintf("int2(%s.get_width(uint(%s)), %s.get_height(uint(%s)))", tex, a[1], tex, a[1]))
	case .Image_Load:
		return wrap_pre(pre[:], fmt.aprintf("%s.read(uint2(%s))", msl_image(m, args[0]), a[1]))
	case .Image_Store:
		img := msl_image(m, args[0])
		return wrap_pre(pre[:], fmt.aprintf("(oksl_fence(%s), %s.write(%s, uint2(%s)), oksl_fence(%s))", img, img, a[2], a[1], img))
	case .Image_Size:
		img := msl_image(m, args[0])
		return wrap_pre(pre[:], fmt.aprintf("int2(%s.get_width(), %s.get_height())", img, img))
	}
	return ""
}

@(private)
msl_atomic :: proc(m: ^Msl, id: Expr_Id, discard := false) -> string {
	u := m.u
	e := u.exprs[id]
	b := e.builtin
	t := ty(u, e.type)
	args := args_of(u, id)
	pre := make([dynamic]string, context.temp_allocator)
	atom_t := "atomic_int" if t.base == .Int else "atomic_uint"
	ptr_expr: string
	if plv, is_ptr := msl_ptr_prepare(m, args[0], &pre); is_ptr {
		if plv.vec_ref != "" {
			ptr_expr = fmt.aprintf("((device %s*)&(%s) + %s)", atom_t, plv.vec_ref, plv.vec_idx)
		} else {
			ptr_expr = fmt.aprintf("(device %s*)&(%s)", atom_t, plv.ref)
		}
	} else if bp, is_buf := buf_path(u, args[0]); is_buf {
		buf_ptr, base_var := msl_buf_prepare(m, bp, &pre)
		off := int(bp.swz[0]) if bp.swz_len == 1 else 0
		elem := fmt.aprintf("%s[%s]", buf_ptr, base_var) if off == 0 else fmt.aprintf("%s[%s + %du]", buf_ptr, base_var, off)
		ptr_expr = fmt.aprintf("(device %s*)&%s", atom_t, elem)
	} else {
		sp, _ := msl_sh_path(m, args[0])
		base_var := msl_sh_prepare(m, sp, &pre)
		off := (0 if base_var != "" else sp.word_off) + (int(sp.swz[0]) if sp.swz_len == 1 else 0)
		ptr_expr = fmt.aprintf("(threadgroup %s*)&%s", atom_t, msl_sh_ref(base_var, off))
	}
	call_expr: string
	if b == .Atomic_Comp_Swap {
		if !m.has_cas {
			m.has_cas = true
			strings.write_string(&m.helpers, "template<typename P, typename T> inline T oksl_cas(P p, T cmp, T val) {\n\tT old;\n\tdo { old = cmp; } while (!atomic_compare_exchange_weak_explicit(p, &old, val, memory_order_relaxed, memory_order_relaxed) && old == cmp);\n\treturn old;\n}\n")
		}
		cmp_var := msl_temp(m, t)
		val_var := msl_temp(m, t)
		append(&pre, fmt.aprintf("(%s = %s)", cmp_var, msl_expr(m, args[1])))
		append(&pre, fmt.aprintf("(%s = %s)", val_var, msl_expr(m, args[2])))
		call_expr = fmt.aprintf("oksl_cas(%s, %s, %s)", ptr_expr, cmp_var, val_var)
	} else {
		val_str := msl_expr(m, args[1])
		if may_write(u, args[1]) {
			val_var := msl_temp(m, t)
			append(&pre, fmt.aprintf("(%s = %s)", val_var, val_str))
			val_str = val_var
		}
		fn_name: string
		#partial switch b {
		case .Atomic_Add:
			fn_name = "atomic_fetch_add_explicit"
		case .Atomic_Min:
			fn_name = "atomic_fetch_min_explicit"
		case .Atomic_Max:
			fn_name = "atomic_fetch_max_explicit"
		case .Atomic_And:
			fn_name = "atomic_fetch_and_explicit"
		case .Atomic_Or:
			fn_name = "atomic_fetch_or_explicit"
		case .Atomic_Xor:
			fn_name = "atomic_fetch_xor_explicit"
		case .Atomic_Exchange:
			fn_name = "atomic_exchange_explicit"
		}
		call_expr = fmt.aprintf("%s(%s, %s, memory_order_relaxed)", fn_name, ptr_expr, val_str)
	}
	if !discard {
		// Work around an Apple Metal compiler bug (seen on M4, macOS 27.0.1;
		// testdata/probe_eval.comp, testdata/probe_old.comp): when an atomic's
		// return value is fed directly into another uniform-address atomic,
		// SIMD coalescing drops the per-lane offset and passes only the SIMD
		// group's base value. Binding used results to a volatile local forces
		// a per-lane reload.
		vtmp := msl_temp(m, t, true)
		append(&pre, fmt.aprintf("(%s = %s)", vtmp, call_expr))
		return wrap_pre(pre[:], fmt.aprintf("%s(%s)", msl_type(m, t), vtmp))
	}
	return wrap_pre(pre[:], call_expr)
}

// Each built-in in Metal: a function called with the arguments (those in
// BUILTINS' broadcast sets splatted), or an expression whose %s take them.
// The rest are written by hand above.
@(rodata)
MSL_BUILTINS := #partial [Builtin]string {
	.Radians            = "(%s * 0.0174532925f)",
	.Degrees            = "(%s * 57.2957795f)",
	.Sin                = "sin",
	.Cos                = "cos",
	.Tan                = "tan",
	.Asin               = "asin",
	.Acos               = "acos",
	.Atan               = "atan",
	.Atan2              = "atan2",
	.Sinh               = "sinh",
	.Cosh               = "cosh",
	.Tanh               = "tanh",
	.Asinh              = "asinh",
	.Acosh              = "acosh",
	.Atanh              = "atanh",
	.Pow                = "pow",
	.Exp                = "exp",
	.Log                = "log",
	.Exp2               = "exp2",
	.Log2               = "log2",
	.Sqrt               = "sqrt",
	.Inversesqrt        = "rsqrt",
	.Floor              = "floor",
	.Ceil               = "ceil",
	.Fract              = "fract",
	.Trunc              = "trunc",
	.Round              = "round",
	.Round_Even         = "rint",
	.Abs                = "abs",
	.Sign               = "sign",
	// GLSL's mod (x - y * floor(x / y)), not Metal's fmod.
	.Mod                = "oksl_mod",
	.Min                = "min",
	.Max                = "max",
	.Clamp              = "clamp",
	.Mix                = "mix",
	.Mix_Bool           = "select",
	.Step               = "step",
	.Smoothstep         = "smoothstep",
	.Normalize          = "normalize",
	.Length             = "length",
	.Distance           = "distance",
	.Cross              = "cross",
	.Faceforward        = "faceforward",
	.Reflect            = "reflect",
	.Refract            = "refract",
	.Transpose          = "transpose",
	.Determinant        = "determinant",
	.Inverse            = "oksl_inverse",
	.Isnan              = "isnan",
	.Isinf              = "isinf",
	.Less_Than          = "(%s < %s)",
	.Less_Than_Equal    = "(%s <= %s)",
	.Greater_Than       = "(%s > %s)",
	.Greater_Than_Equal = "(%s >= %s)",
	.Equal              = "(%s == %s)",
	.Not_Equal          = "(%s != %s)",
	.Any                = "any",
	.All                = "all",
	.Not                = "(!%s)",
	.Dfdx               = "dfdx",
	.Dfdy               = "dfdy",
	.Fwidth             = "fwidth",
	.Matrix_Comp_Mult   = "oksl_comp_mult",
	.Outer_Product      = "oksl_outer",
}
