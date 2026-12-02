package oksl

import "core:mem/virtual"
import "core:strings"

// A vertex and a fragment shader compiled together (GLSL ES 3.0, each with
// an optional prelude), so what passes between them agrees: varyings are
// matched by name, as GLSL ES 3.00 links them, and each name gets one
// location in both stages, and push blocks must match across stages.
// Each stage is an ordinary Module.
//
//     p, errors, ok := oksl.compile_pipeline({vertex = vs, fragment = fs, vertex_prelude = vp, fragment_prelude = fp})
//     defer oksl.destroy_pipeline(p)

Pipeline_Desc :: struct {
	vertex, fragment:                 string,
	// Declarations ahead of each stage's source (Options.prelude).
	vertex_prelude, fragment_prelude: string,
}

Pipeline :: struct {
	vertex, fragment: ^Module,
	errors:           [dynamic]Error,
}

// Compiles and links a vertex and a fragment shader. Errors name their
// source ("Fragment:12:7: ...", "Vertex prelude:3:1: ..."); a fragment
// input the vertex shader does not write, or writes with another type or
// interpolation, is an error. Everything lives until `destroy_pipeline`.
compile_pipeline :: proc(desc: Pipeline_Desc, options := Options{}) -> (p: ^Pipeline, errors: []Error, ok: bool) {
	p = new(Pipeline)
	p.errors = make([dynamic]Error)
	Stage_Source :: struct {
		stage:        Stage,
		source:       string,
		prelude:      string,
		src, pre_src: Source,
	}
	stages := [2]Stage_Source {
		{.Vertex, desc.vertex, desc.vertex_prelude, .Vertex, .Vertex_Prelude},
		{.Fragment, desc.fragment, desc.fragment_prelude, .Fragment, .Fragment_Prelude},
	}
	units: [2]^Unit
	checked: [2]Checked
	modules: [2]^Module
	ok = true
	for st, i in stages {
		m, made := module_new()
		if !made {
			// destroy_pipeline frees the stage made already.
			p.vertex = modules[0]
			return p, p.errors[:], false
		}
		modules[i] = m
		o := options
		o.profile, o.stage, o.prelude = .Glsl, st.stage, st.prelude
		{
			context.allocator = virtual.arena_allocator(&m.arena)
			u, toks, front_ok := module_front(st.source, o, st.src, st.pre_src)
			units[i] = u
			stage_ok := front_ok
			if stage_ok {
				checked[i], stage_ok = module_check(u, toks)
			}
			ok &&= stage_ok
		}
		for e in units[i].errors {
			kept := e
			if kept.pos.src == .Main {
				// Positionless (no main): the stage's.
				kept.pos.src = st.src
			}
			append(&p.errors, kept)
		}
	}
	p.vertex, p.fragment = modules[0], modules[1]
	if !ok {
		return p, p.errors[:], false
	}
	link_stages(units[0], &checked[0], units[1], &checked[1], &p.errors)
	if len(p.errors) > 0 {
		return p, p.errors[:], false
	}
	for st, i in stages {
		o := options
		o.profile, o.stage = .Glsl, st.stage
		module_emit(modules[i], units[i], &checked[i], o)
	}
	return p, p.errors[:], true
}

destroy_pipeline :: proc(p: ^Pipeline) {
	if p == nil {
		return
	}
	destroy(p.vertex)
	destroy(p.fragment)
	delete(p.errors)
	free(p)
}

// Gives each fragment input the location of the vertex output of the same
// name (the vertex shader's own: explicit, or the next free one in its
// declaration order).
@(private)
link_stages :: proc(vu: ^Unit, vc: ^Checked, fu: ^Unit, fc: ^Checked, errors: ^[dynamic]Error) {
	report :: proc(errors: ^[dynamic]Error, s: Symbol, code: Error_Code, a := "", b := "", n: i64 = 0, m: i64 = 0) {
		append(errors, Error{pos = s.pos, code = code, name = s.name, a = a, b = b, n = n, m = m})
	}
	next: for &row in fc.interface {
		if row.kind != .Stage_In {
			continue
		}
		fs := fu.syms[row.sym]
		for out in vc.interface {
			vs := vu.syms[out.sym]
			if out.kind != .Stage_Out || vs.name != fs.name {
				continue
			}
			ft, vt := ty(fu, fs.type), ty(vu, vs.type)
			explicit := fu.vars[fs.decl].location
			switch {
			case ft != vt:
				report(errors, fs, .Varying_Type, a = type_name(vu, vt, fu.allocator), b = type_name(fu, ft, fu.allocator))
			case out.flat != row.flat:
				report(errors, fs, .Varying_Flat)
			case explicit >= 0 && explicit != out.binding:
				report(errors, fs, .Varying_Location, n = i64(explicit), m = i64(out.binding))
			}
			row.binding, row.offset = out.binding, out.offset
			fu.syms[row.sym].index = int(out.binding)
			continue next
		}
		report(errors, fs, .Varying_Unwritten)
	}
	// The fragment reads the vertex shader's record.
	fc.varying_floats = vc.varying_floats
	link_push_blocks(vu, vc, fu, fc, errors)
}

@(private)
push_types_equal :: proc(au: ^Unit, at: Type, bu: ^Unit, bt: Type) -> bool {
	if at.base != bt.base || at.rows != bt.rows || at.cols != bt.cols || at.array != bt.array {
		return false
	}
	if at.base != .Struct {
		return true
	}
	as := au.structs[at.strukt]
	bs := bu.structs[bt.strukt]
	if as.name != bs.name {
		return false
	}
	af := struct_fields(au, at.strukt)
	bf := struct_fields(bu, bt.strukt)
	if len(af) != len(bf) {
		return false
	}
	for i in 0 ..< len(af) {
		if af[i].name != bf[i].name {
			return false
		}
		if odin_field_offset(au, at.strukt, i32(i)) != odin_field_offset(bu, bt.strukt, i32(i)) {
			return false
		}
		if !push_types_equal(au, ty(au, af[i].type), bu, ty(bu, bf[i].type)) {
			return false
		}
	}
	return true
}

@(private)
link_push_blocks :: proc(vu: ^Unit, vc: ^Checked, fu: ^Unit, fc: ^Checked, errors: ^[dynamic]Error) {
	stage_pos :: proc(pos: Pos, fallback: Source) -> Pos {
		out := pos
		if out.src == .Main {
			out.src = fallback
		}
		return out
	}
	if !vc.push.present && !fc.push.present {
		return
	}
	if vc.push.present != fc.push.present {
		if (vc.push.present && vc.push.fixed_rule) || (fc.push.present && fc.push.fixed_rule) {
			pu, pc := vu if vc.push.present else fu, vc if vc.push.present else fc
			src := Source.Vertex if vc.push.present else Source.Fragment
			a_stage := "vertex" if vc.push.present else "fragment"
			b_stage := "fragment" if vc.push.present else "vertex"
			kind, name := "uniform", pc.push.name
			if len(pc.uniforms) > 0 {
				name = pu.syms[pc.uniforms[0]].name
			} else {
				for ch in 0 ..< SAMPLER_COUNT {
					if pc.channels[ch] != 0 {
						kind = "sampler"
						name = pu.syms[pc.channels[ch]].name
						break
					}
				}
			}
			append(errors, Error{pos = stage_pos(pc.push.pos, src), code = .Uniform_Stage_Push_Missing, name = name, a = kind, b = a_stage, c = b_stage})
			return
		}
		src := Source.Vertex if vc.push.present else Source.Fragment
		pos := vc.push.pos if vc.push.present else fc.push.pos
		name := vc.push.name if vc.push.present else fc.push.name
		a := "vertex" if vc.push.present else "fragment"
		b := "fragment" if vc.push.present else "vertex"
		append(errors, Error{pos = stage_pos(pos, src), code = .Push_Stage_Missing, name = name, a = a, b = b})
		return
	}
	if vc.push.name != fc.push.name {
		append(errors, Error{pos = stage_pos(fc.push.pos, .Fragment), code = .Push_Stage_Name, a = vc.push.name, b = fc.push.name})
		return
	}
	if vc.push.fixed_rule && fc.push.fixed_rule {
		find_sym :: proc(u: ^Unit, syms: []Sym_Id, name: string) -> (Symbol, bool) {
			for id in syms {
				if u.syms[id].name == name {
					return u.syms[id], true
				}
			}
			return {}, false
		}
		collect_channels :: proc(channels: [SAMPLER_COUNT]Sym_Id) -> ([SAMPLER_COUNT]Sym_Id, int) {
			out: [SAMPLER_COUNT]Sym_Id
			n := 0
			for id in channels {
				if id != 0 {
					out[n] = id
					n += 1
				}
			}
			return out, n
		}
		List_Spec :: struct {
			missing_code, type_code, order_code: Error_Code,
			is_sampler:                          bool,
		}
		check_stage_list :: proc(vu, fu: ^Unit, vlist, flist: []Sym_Id, spec: List_Spec, errors: ^[dynamic]Error) {
			bad := false
			for vid in vlist {
				vs := vu.syms[vid]
				if _, ok := find_sym(fu, flist, vs.name); !ok {
					append(errors, Error{pos = stage_pos(vs.pos, .Vertex), code = spec.missing_code, name = vs.name, a = "vertex", b = "fragment"})
					bad = true
				}
			}
			for fid in flist {
				fs := fu.syms[fid]
				vs, ok := find_sym(vu, vlist, fs.name)
				if !ok {
					append(errors, Error{pos = stage_pos(fs.pos, .Fragment), code = spec.missing_code, name = fs.name, a = "fragment", b = "vertex"})
					bad = true
					continue
				}
				vt, ft := ty(vu, vs.type), ty(fu, fs.type)
				if vt != ft {
					append(errors, Error{
						pos  = stage_pos(fs.pos, .Fragment),
						code = spec.type_code,
						name = fs.name,
						a    = type_name(vu, vt, fu.allocator),
						b    = type_name(fu, ft, fu.allocator),
					})
					bad = true
				}
			}
			if !bad {
				for i in 0 ..< len(vlist) {
					vs := vu.syms[vlist[i]]
					fs := fu.syms[flist[i]]
					if vs.name != fs.name {
						append(errors, Error{
							pos  = stage_pos(fs.pos, .Fragment),
							code = spec.order_code,
							name = fs.name,
							a    = vs.name,
							n    = i64(i) if spec.is_sampler else i64(fs.index),
						})
						break
					}
				}
			}
		}
		check_stage_list(vu, fu, vc.uniforms, fc.uniforms, {.Uniform_Stage_Missing, .Uniform_Stage_Type, .Uniform_Stage_Order, false}, errors)
		vchans, nv := collect_channels(vc.channels)
		fchans, nf := collect_channels(fc.channels)
		check_stage_list(vu, fu, vchans[:nv], fchans[:nf], {.Sampler_Stage_Missing, .Sampler_Stage_Type, .Sampler_Stage_Order, true}, errors)
		return
	}
	if len(vc.push.fields) != len(fc.push.fields) {
		append(errors, Error{pos = stage_pos(fc.push.pos, .Fragment), code = .Push_Stage_Count, name = vc.push.name, n = i64(len(vc.push.fields)), m = i64(len(fc.push.fields))})
		return
	}
	for i in 0 ..< len(vc.push.fields) {
		vs := vu.syms[vc.push.fields[i]]
		fs := fu.syms[fc.push.fields[i]]
		if vs.name != fs.name {
			append(errors, Error{pos = stage_pos(fs.pos, .Fragment), code = .Push_Stage_Field_Name, n = i64(i), a = vs.name, b = fs.name})
			continue
		}
		vt, ft := ty(vu, vs.type), ty(fu, fs.type)
		if vs.storage != fs.storage || !push_types_equal(vu, vt, fu, ft) {
			if vs.storage == fs.storage && vt.base == .Struct && ft.base == .Struct && vu.structs[vt.strukt].name == fu.structs[ft.strukt].name {
				append(errors, Error{pos = stage_pos(fs.pos, .Fragment), code = .Push_Stage_Struct_Diff, name = fs.name, a = vu.structs[vt.strukt].name})
				continue
			}
			a_str := type_name(vu, vt, fu.allocator)
			b_str := type_name(fu, ft, fu.allocator)
			if vs.storage == .Push_Ptr {
				a_str = strings.concatenate({"readonly ", a_str, "*"}, fu.allocator)
			}
			if fs.storage == .Push_Ptr {
				b_str = strings.concatenate({"readonly ", b_str, "*"}, fu.allocator)
			}
			append(errors, Error{pos = stage_pos(fs.pos, .Fragment), code = .Push_Stage_Field_Type, name = fs.name, a = a_str, b = b_str})
			continue
		}
		if vs.index != fs.index {
			append(errors, Error{pos = stage_pos(fs.pos, .Fragment), code = .Push_Stage_Field_Offset, name = fs.name, n = i64(vs.index), m = i64(fs.index)})
		}
	}
}

// Where uniform `name` is in the module's block, and its type: for hosts
// that look the offsets up once and write the block themselves. Not found
// (undeclared, or unused in a GLSL shader): ok is false.
uniform_offset :: proc(m: ^Module, name: string) -> (offset: int, type: Type, ok: bool) {
	info := find_uniform(m, name) or_return
	return info.offset, info.type, true
}
