package oksl

// SPIR-V emission of statements and expressions (see spirv.odin for the
// module, types and interface).

// ---- statements ------------------------------------------------------------------------

@(private)
emit_block :: proc(s: ^Spv, id: Stmt_Id) {
	for b in list(s.u, s.u.stmts[id].body) {
		if s.terminated {
			// Statements after return/break/continue/discard never run.
			return
		}
		emit_stmt(s, Stmt_Id(b))
	}
}

@(private)
emit_stmt :: proc(s: ^Spv, id: Stmt_Id) {
	u := s.u
	if id == 0 || s.terminated {
		return
	}
	st := u.stmts[id]
	switch st.kind {
	case .Empty:
	case .Block:
		emit_block(s, id)
	case .Decl:
		for d in list(u, st.decls) {
			v := u.vars[d]
			t := sym_type(u, v.sym)
			ptr := local_sym(s, v.sym)
			if v.init != 0 {
				inst(&s.body, .Store, ptr, emit_expr(s, v.init))
			} else {
				inst(&s.body, .Store, ptr, const_null(s, type_id(s, t)))
			}
		}
	case .Expr:
		emit_expr(s, st.expr)
	case .If:
		cond := emit_expr(s, st.expr)
		then_l := new_id(s)
		merge := new_id(s)
		else_l := merge
		if st.else_ != 0 {
			else_l = new_id(s)
		}
		inst(&s.body, .Selection_Merge, merge, 0)
		terminate(s, .Branch_Conditional, cond, then_l, else_l)
		label(s, then_l)
		emit_stmt(s, st.then_)
		then_term := s.terminated
		if !s.terminated {
			terminate(s, .Branch, merge)
		}
		else_term := false
		if st.else_ != 0 {
			label(s, else_l)
			emit_stmt(s, st.else_)
			else_term = s.terminated
			if !s.terminated {
				terminate(s, .Branch, merge)
			}
		}
		label(s, merge)
		if then_term && else_term {
			terminate(s, .Unreachable)
		}
	case .For, .While:
		emit_stmt(s, st.init)
		header := new_id(s)
		cond_l := new_id(s)
		body_l := new_id(s)
		cont := new_id(s)
		merge := new_id(s)
		terminate(s, .Branch, header)
		label(s, header)
		inst(&s.body, .Loop_Merge, merge, cont, 0)
		terminate(s, .Branch, cond_l)
		label(s, cond_l)
		append(&s.loops, Loop_Target{merge = merge, cont = cont, broke = st.expr != 0})
		if st.expr != 0 {
			c := emit_expr(s, st.expr)
			terminate(s, .Branch_Conditional, c, body_l, merge)
		} else {
			terminate(s, .Branch, body_l)
		}
		label(s, body_l)
		emit_stmt(s, st.then_)
		if !s.terminated {
			s.loops[len(s.loops) - 1].continued = true
			terminate(s, .Branch, cont)
		}
		target := pop(&s.loops)
		label(s, cont)
		if target.continued && st.step != 0 {
			emit_expr(s, st.step)
		}
		terminate(s, .Branch, header)
		label(s, merge)
		if !target.broke {
			terminate(s, .Unreachable)
		}
	case .Do_While:
		header := new_id(s)
		body_l := new_id(s)
		cont := new_id(s)
		merge := new_id(s)
		terminate(s, .Branch, header)
		label(s, header)
		inst(&s.body, .Loop_Merge, merge, cont, 0)
		terminate(s, .Branch, body_l)
		label(s, body_l)
		append(&s.loops, Loop_Target{merge = merge, cont = cont})
		emit_stmt(s, st.then_)
		if !s.terminated {
			s.loops[len(s.loops) - 1].continued = true
			terminate(s, .Branch, cont)
		}
		target := pop(&s.loops)
		label(s, cont)
		if target.continued {
			c := emit_expr(s, st.expr)
			terminate(s, .Branch_Conditional, c, header, merge)
		} else {
			terminate(s, .Branch, header)
		}
		label(s, merge)
		if !target.broke && !target.continued {
			terminate(s, .Unreachable)
		}
	case .Break:
		l := &s.loops[len(s.loops) - 1]
		l.broke = true
		terminate(s, .Branch, l.merge)
	case .Continue:
		l := &s.loops[len(s.loops) - 1]
		l.continued = true
		terminate(s, .Branch, l.cont)
	case .Discard:
		terminate(s, .Terminate_Invocation if u.layout == .Oplat else .Kill)
	case .Switch:
		emit_switch(s, st)
	case .Case, .Default:
		// Handled by emit_switch.
	case .Return:
		if st.expr != 0 {
			terminate(s, .Return_Value, emit_expr(s, st.expr))
		} else {
			terminate(s, .Return)
		}
	}
}

// OpSwitch over the labels. Structured SPIR-V only lets a case fall into
// the case right after it in operand order (default first), so instead of
// branching between cases each label's block runs the statements from the
// label to the end of the body until one ends the path (break, return,
// ...): fallthrough becomes the following cases' code repeated, and every
// case leaves through the merge block. Adjacent labels share a block.
@(private)
emit_switch :: proc(s: ^Spv, st: Stmt) {
	u := s.u
	sel := emit_expr(s, st.expr)
	body := list(u, st.body)
	merge := new_id(s)
	blocks := make([]u32, len(body), context.temp_allocator)
	starts := make([dynamic]int, context.temp_allocator)
	default_l := merge
	words := make([dynamic]u32, context.temp_allocator)
	append(&words, sel, 0)
	for b, i in body {
		k := u.stmts[b].kind
		if k != .Case && k != .Default {
			continue
		}
		prev := u.stmts[body[i - 1]].kind if i > 0 else Stmt_Kind.Empty
		if i > 0 && (prev == .Case || prev == .Default) {
			blocks[i] = blocks[i - 1]
		} else {
			blocks[i] = new_id(s)
			append(&starts, i)
		}
		if k == .Default {
			default_l = blocks[i]
		} else {
			append(&words, u32(u.stmts[b].value), blocks[i])
		}
	}
	words[1] = default_l
	inst(&s.body, .Selection_Merge, merge, 0)
	terminate(s, .Switch, ..words[:])
	cont := s.loops[len(s.loops) - 1].cont if len(s.loops) > 0 else 0
	append(&s.loops, Loop_Target{merge = merge, cont = cont})
	reaches_merge := default_l == merge
	for start in starts {
		label(s, blocks[start])
		for b in body[start:] {
			k := u.stmts[b].kind
			if k == .Case || k == .Default {
				continue
			}
			emit_stmt(s, Stmt_Id(b))
			if s.terminated {
				break
			}
		}
		if !s.terminated {
			terminate(s, .Branch, merge)
			reaches_merge = true
		}
	}
	target := pop(&s.loops)
	if target.continued && len(s.loops) > 0 {
		s.loops[len(s.loops) - 1].continued = true
	}
	label(s, merge)
	if !reaches_merge && !target.broke {
		terminate(s, .Unreachable)
	}
}

// ---- lvalues ---------------------------------------------------------------------------

// True when `e` names memory (so indexing can use access chains).
@(private)
is_push_field_root :: proc(u: ^Unit, id: Expr_Id) -> bool {
	e := u.exprs[id]
	#partial switch e.kind {
	case .Ident:
		if e.sym == 0 {
			return false
		}
		st := u.syms[e.sym].storage
		return st == .Push_Block || st == .Push_Field
	case .Index:
		return is_push_field_root(u, e.a)
	case .Field:
		return e.swizzle_len == 0 && is_push_field_root(u, e.a)
	}
	return false
}

addressable :: proc(u: ^Unit, id: Expr_Id) -> bool {
	e := u.exprs[id]
	#partial switch e.kind {
	case .Ident:
		if e.sym == 0 {
			return false
		}
		st := u.syms[e.sym].storage
		return st != .Channel && st != .Storage_Image && st != .Work_Group_Size && !(u.layout == .Oplat && (st == .Uniform || st == .Builtin_Uniform))
	case .Index:
		// RADV/ACO lowers divergent PushConstant indexing (OpAccessChain into
		// PushConstant with a non-constant index) using uniform scalar loads,
		// so load the composite by value and extract dynamically when indexed
		// under .Oplat.
		if u.layout == .Oplat && is_push_field_root(u, e.a) {
			ix := u.exprs[e.b]
			if ix.kind != .Int_Lit && ix.kind != .Uint_Lit {
				return false
			}
		}
		return addressable(u, e.a)
	case .Field:
		return e.swizzle_len == 0 && addressable(u, e.a)
	}
	return false
}

@(private)
local_sym :: proc(s: ^Spv, sym: Sym_Id) -> u32 {
	if s.sym_ids[sym] == 0 {
		s.sym_ids[sym] = local_var(s, sym_type(s.u, sym), s.u.syms[sym].name)
	}
	return s.sym_ids[sym]
}

@(private)
emit_lvalue :: proc(s: ^Spv, id: Expr_Id) -> LValue {
	u := s.u
	e := u.exprs[id]
	#partial switch e.kind {
	case .Ident:
		sym := u.syms[e.sym]
		t := ty(u, sym.type)
		switch sym.storage {
		case .Uniform, .Builtin_Uniform:
			idx := s.members[e.sym] if sym.storage == .Uniform else builtin_member_index(sym.index)
			as_uint := t.base == .Bool
			ptr := new_id(s)
			inst(&s.body, .Access_Chain, ptr_type(s, SC_UNIFORM, s.member_types[idx]), ptr, s.block_var, const_u32(s, idx))
			return {ptr = ptr, type = t, storage = SC_UNIFORM, as_uint = as_uint}
		case .Push_Field:
			idx := s.members[e.sym]
			ptr := new_id(s)
			inst(&s.body, .Access_Chain, ptr_type(s, SC_PUSH_CONSTANT, s.member_types[idx]), ptr, s.block_var, const_u32(s, idx))
			return {ptr = ptr, type = t, storage = SC_PUSH_CONSTANT}
		case .Global:
			return {ptr = s.sym_ids[e.sym], type = t, storage = SC_PRIVATE}
		case .Shared:
			return {ptr = s.sym_ids[e.sym], type = t, storage = SC_WORKGROUP}
		case .Stage_In:
			return {ptr = s.sym_ids[e.sym], type = t, storage = SC_INPUT}
		case .Stage_Out:
			return {ptr = s.sym_ids[e.sym], type = t, storage = SC_OUTPUT}
		case .Local, .Param:
			return {ptr = local_sym(s, e.sym), type = t, storage = SC_FUNCTION}
		case .Channel, .Buffer, .Storage_Image, .Work_Group_Size, .Push_Block, .Push_Ptr, .Push_Texture, .Push_Sampler, .Push_Image:
		}
	case .Index:
		base := emit_lvalue(s, e.a)
		idx := emit_expr(s, e.b)
		if base.swz_len > 0 {
			t_uint := type_id(s, T_UINT)
			iu := idx if expr_type(u, e.b).base == .Uint else unop(s, .Bitcast, t_uint, idx)
			mapped := const_u32(s, u32(base.swz[0]))
			for k in 1 ..< base.swz_len {
				cond := binop_raw(s, .I_Equal, type_id(s, T_BOOL), iu, const_u32(s, u32(k)))
				sel := new_id(s)
				inst(&s.body, .Select, t_uint, sel, cond, const_u32(s, u32(base.swz[k])), mapped)
				mapped = sel
			}
			base.swz_len = 0
			return chain(s, base, mapped, ty(u, e.type))
		}
		return chain(s, base, idx, ty(u, e.type))
	case .Field:
		base := emit_lvalue(s, e.a)
		if e.swizzle_len > 0 {
			if is_scalar(base.type) {
				return base
			}
			if base.swz_len == 0 {
				base.swz = e.swizzle
			} else {
				composed: [4]u8
				for k in 0 ..< int(e.swizzle_len) {
					composed[k] = base.swz[e.swizzle[k]]
				}
				base.swz = composed
			}
			base.swz_len = int(e.swizzle_len)
			return base
		}
		return chain(s, base, const_i32(s, e.field), ty(u, e.type))
	}
	return {}
}

@(private)
chain :: proc(s: ^Spv, base: LValue, index: u32, result: Type) -> LValue {
	rt := result
	if base.as_uint {
		rt.base = .Uint
	}
	pt := push_type_id(s, rt) if base.storage == SC_PUSH_CONSTANT else type_id(s, rt)
	ptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, base.storage, pt), ptr, base.ptr, index)
	return {ptr = ptr, type = result, storage = base.storage, as_uint = base.as_uint}
}

@(private)
load_lvalue :: proc(s: ^Spv, lv: LValue) -> u32 {
	t := lv.type
	if (lv.storage == SC_UNIFORM || lv.storage == SC_PUSH_CONSTANT) && t.array > 0 {
		// A whole std140 or push array becomes a plain array value.
		elems := make([]u32, int(t.array), context.temp_allocator)
		for &el, i in elems {
			el = load_lvalue(s, chain(s, lv, const_i32(s, i32(i)), elem_type(t)))
		}
		return construct(s, type_id(s, t), ..elems)
	}
	if lv.storage == SC_PUSH_CONSTANT && t.base == .Struct {
		fields := struct_fields(s.u, t.strukt)
		parts := make([]u32, len(fields), context.temp_allocator)
		for f, i in fields {
			parts[i] = load_lvalue(s, chain(s, lv, const_i32(s, i32(i)), ty(s.u, f.type)))
		}
		return construct(s, type_id(s, t), ..parts)
	}
	v: u32
	if lv.as_uint {
		ut := with_base(t, .Uint)
		raw := new_id(s)
		inst(&s.body, .Load, type_id(s, ut), raw, lv.ptr)
		v = convert(s, raw, ut, t)
	} else {
		v = new_id(s)
		inst(&s.body, .Load, type_id(s, t), v, lv.ptr)
	}
	if lv.swz_len > 0 {
		return swizzle_value(s, v, t, lv.swz, lv.swz_len)
	}
	return v
}

@(private)
swizzle_value :: proc(s: ^Spv, v: u32, t: Type, swz: [4]u8, n: int) -> u32 {
	if is_scalar(t) {
		if n == 1 {
			return v
		}
		parts := make([]u32, n, context.temp_allocator)
		for &p in parts {
			p = v
		}
		return construct(s, type_id(s, vec_type(t.base, n)), ..parts)
	}
	if n == 1 {
		return extract(s, type_id(s, scalar_of(t)), v, u32(swz[0]))
	}
	id := new_id(s)
	words := make([dynamic]u32, context.temp_allocator)
	append(&words, type_id(s, vec_type(t.base, n)), id, v, v)
	for i in 0 ..< n {
		append(&words, u32(swz[i]))
	}
	inst_words(&s.body, .Vector_Shuffle, words[:])
	return id
}

@(private)
store_lvalue :: proc(s: ^Spv, lv: LValue, v: u32) {
	t := lv.type
	if lv.swz_len == 0 || is_scalar(t) {
		inst(&s.body, .Store, lv.ptr, v)
		return
	}
	old := new_id(s)
	inst(&s.body, .Load, type_id(s, t), old, lv.ptr)
	nv := new_id(s)
	if lv.swz_len == 1 {
		inst(&s.body, .Composite_Insert, type_id(s, t), nv, v, old, u32(lv.swz[0]))
	} else {
		// Component i comes from the new value where the swizzle writes it,
		// else from the old value.
		words := make([dynamic]u32, context.temp_allocator)
		append(&words, type_id(s, t), nv, old, v)
		for i in 0 ..< int(t.rows) {
			sel := u32(i)
			for k in 0 ..< lv.swz_len {
				if int(lv.swz[k]) == i {
					sel = u32(int(t.rows) + k)
				}
			}
			append(&words, sel)
		}
		inst_words(&s.body, .Vector_Shuffle, words[:])
	}
	inst(&s.body, .Store, lv.ptr, nv)
}

@(private)
Spv_Buf_LV :: struct {
	path:      Buf_Path,
	buf_var:   u32,
	base_word: u32,
	sc:        u32,
	aligned:   u32,
}

@(private)
emit_buf_lvalue :: proc(s: ^Spv, p: Buf_Path) -> Spv_Buf_LV {
	u := s.u
	t_uint := type_id(s, T_UINT)
	idx := emit_expr(s, p.elem_idx)
	if expr_type(u, p.elem_idx).base == .Int {
		idx = unop(s, .Bitcast, t_uint, idx)
	}
	base := binop_raw(s, .I_Mul, t_uint, idx, const_u32(s, u32(p.stride_words)))
	if p.word_off != 0 {
		base = binop_raw(s, .I_Add, t_uint, base, const_u32(s, u32(p.word_off)))
	}
	for dyn in p.dyns {
		t_int := type_id(s, T_INT)
		ci := emit_expr(s, dyn.expr)
		if expr_type(u, dyn.expr).base == .Uint {
			ci = unop(s, .Bitcast, t_int, ci)
		}
		clamped := ext(s, t_int, .S_Clamp, ci, const_i32(s, 0), const_i32(s, i32(dyn.limit - 1)))
		cu := unop(s, .Bitcast, t_uint, clamped)
		if dyn.swz_len > 0 {
			mapped := const_u32(s, u32(dyn.swz[0]))
			for k in 1 ..< dyn.limit {
				cond := binop_raw(s, .I_Equal, type_id(s, T_BOOL), cu, const_u32(s, u32(k)))
				sel := new_id(s)
				inst(&s.body, .Select, t_uint, sel, cond, const_u32(s, u32(dyn.swz[k])), mapped)
				mapped = sel
			}
			cu = mapped
		}
		if dyn.stride != 1 {
			cu = binop_raw(s, .I_Mul, t_uint, cu, const_u32(s, u32(dyn.stride)))
		}
		base = binop_raw(s, .I_Add, t_uint, base, cu)
	}
	return {path = p, buf_var = s.sym_ids[p.sym], base_word = base, sc = SC_UNIFORM}
}

@(private)
load_buf_lvalue :: proc(s: ^Spv, blv: Spv_Buf_LV) -> u32 {
	p := blv.path
	if p.swz_len == 0 {
		return buffer_value(s, blv.buf_var, p.type, blv.base_word, 0, blv.sc, blv.aligned)
	}
	sc := scalar_of(p.type)
	comps: [4]u32
	for k in 0 ..< p.swz_len {
		comps[k] = buffer_value(s, blv.buf_var, sc, blv.base_word, int(p.swz[k]), blv.sc, blv.aligned)
	}
	return construct(s, type_id(s, p.type), ..comps[:p.swz_len])
}

@(private)
store_buf_lvalue :: proc(s: ^Spv, blv: Spv_Buf_LV, val: u32) {
	p := blv.path
	if p.swz_len == 0 {
		buffer_store(s, blv.buf_var, p.type, blv.base_word, 0, val, blv.sc, blv.aligned)
		return
	}
	sc := scalar_of(p.type)
	st := type_id(s, sc)
	for k in 0 ..< p.swz_len {
		ck := extract(s, st, val, u32(k))
		buffer_store(s, blv.buf_var, sc, blv.base_word, int(p.swz[k]), ck, blv.sc, blv.aligned)
	}
}

// ---- expressions -----------------------------------------------------------------------

@(private)
Spv_Psb_LV :: struct {
	ptr:     u32,
	type:    Type,
	swz:     [4]u8,
	swz_len: int,
}

@(private)
load_push_psb_ptr :: proc(s: ^Spv, member_idx: u32) -> u32 {
	psb_ptr_ty := s.member_types[member_idx]
	push_member_ptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, SC_PUSH_CONSTANT, psb_ptr_ty), push_member_ptr, s.block_var, const_u32(s, member_idx))
	psb_ptr := new_id(s)
	inst(&s.body, .Load, psb_ptr_ty, psb_ptr, push_member_ptr)
	return psb_ptr
}

@(private)
emit_psb_clamped_index :: proc(s: ^Spv, expr: Expr_Id, limit: int) -> u32 {
	u := s.u
	ix := u.exprs[expr]
	if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
		return const_u32(s, u32(clamp(int(ix.value), 0, limit - 1)))
	}
	t_int := type_id(s, T_INT)
	ci := emit_expr(s, expr)
	if expr_type(u, expr).base == .Uint {
		ci = unop(s, .Bitcast, t_int, ci)
	}
	clamped := ext(s, t_int, .S_Clamp, ci, const_i32(s, 0), const_i32(s, i32(limit - 1)))
	return unop(s, .Bitcast, type_id(s, T_UINT), clamped)
}

@(private)
emit_psb_term :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	t_uint := type_id(s, T_UINT)
	v := emit_expr(s, id)
	if expr_type(s.u, id).base == .Int {
		v = unop(s, .Bitcast, t_uint, v)
	}
	return v
}

@(private)
append_psb_const_steps :: proc(s: ^Spv, offs: ^[dynamic]u32, val: i64) {
	rem := val
	for rem != 0 {
		step: i32
		if rem > i64(max(i32)) {
			step = max(i32)
		} else if rem < i64(min(i32)) {
			step = min(i32)
		} else {
			step = i32(rem)
		}
		if step < 0 {
			append(offs, const_i32(s, step))
		} else {
			append(offs, const_u32(s, u32(step)))
		}
		rem -= i64(step)
	}
}

@(private)
emit_psb_lvalue :: proc(s: ^Spv, id: Expr_Id) -> (lv: Spv_Psb_LV, ok: bool) {
	u := s.u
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

	t_uint := type_id(s, T_UINT)
	psb_ptr := load_push_psb_ptr(s, s.members[root.sym])

	terms := make([dynamic]Expr_Id, 0, 4, context.temp_allocator)
	const_sum: i64 = 0
	collect_psb_add_terms(u, root.b, &terms, &const_sum)
	term_ids := make([dynamic]u32, 0, len(terms), context.temp_allocator)
	for tid in terms {
		append(&term_ids, emit_psb_term(s, tid))
	}

	step_indices := make([dynamic]u32, 0, len(steps), context.temp_allocator)
	cur_t := ty(u, root.type)
	swz: [4]u8
	swz_len := 0

	#reverse for step in steps {
		se := u.exprs[step]
		#partial switch se.kind {
		case .Field:
			if se.swizzle_len == 0 {
				append(&step_indices, const_u32(s, u32(se.field)))
				cur_t = ty(u, se.type)
			} else if is_scalar(cur_t) {
				swz = {}
				swz_len = int(se.swizzle_len) if se.swizzle_len > 1 else 0
			} else if se.swizzle_len == 1 {
				c := int(se.swizzle[0])
				comp := int(swz[c]) if swz_len > 0 else c
				append(&step_indices, const_u32(s, u32(comp)))
				swz_len = 0
				cur_t = scalar_of(cur_t)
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
					emit_expr(s, se.b)
				}
				swz_len = 0
			} else if swz_len > 0 {
				ix := u.exprs[se.b]
				if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
					c := clamp(int(ix.value), 0, swz_len - 1)
					append(&step_indices, const_u32(s, u32(swz[c])))
				} else {
					cu := emit_psb_clamped_index(s, se.b, swz_len)
					mapped := const_u32(s, u32(swz[0]))
					for k in 1 ..< swz_len {
						cond := binop_raw(s, .I_Equal, type_id(s, T_BOOL), cu, const_u32(s, u32(k)))
						sel := new_id(s)
						inst(&s.body, .Select, t_uint, sel, cond, const_u32(s, u32(swz[k])), mapped)
						mapped = sel
					}
					append(&step_indices, mapped)
				}
				swz_len = 0
				cur_t = scalar_of(cur_t)
			} else {
				limit := int(cur_t.array) if cur_t.array > 0 else (int(cur_t.cols) if is_matrix(cur_t) else int(cur_t.rows))
				append(&step_indices, emit_psb_clamped_index(s, se.b, limit))
				cur_t = ty(u, se.type)
			}
		}
	}

	final_ptr_ty := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, cur_t))

	if len(terms) == 0 && const_sum >= i64(min(i32)) && const_sum <= i64(max(i32)) {
		cidx := const_i32(s, i32(const_sum)) if const_sum < 0 else const_u32(s, u32(const_sum))
		ptr := new_id(s)
		words := make([dynamic]u32, 0, len(step_indices) + 4, context.temp_allocator)
		append(&words, final_ptr_ty, ptr, psb_ptr, const_u32(s, 0), cidx)
		append(&words, ..step_indices[:])
		inst_words(&s.body, .Access_Chain, words[:])
		return {ptr = ptr, type = cur_t, swz = swz, swz_len = swz_len}, true
	}

	if len(term_ids) == 1 && const_sum == 0 {
		elem_idx := term_ids[0]
		ptr := new_id(s)
		words := make([dynamic]u32, 0, len(step_indices) + 4, context.temp_allocator)
		append(&words, final_ptr_ty, ptr, psb_ptr, const_u32(s, 0), elem_idx)
		append(&words, ..step_indices[:])
		inst_words(&s.body, .Access_Chain, words[:])
		return {ptr = ptr, type = cur_t, swz = swz, swz_len = swz_len}, true
	}

	root_t := ty(u, root.type)
	stride_sz, _, _ := odin_layout(u, root_t)
	strided_ptr_ty := ptr_type_strided(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, root_t), u32(stride_sz))

	offs := make([dynamic]u32, 0, len(term_ids) + 2, context.temp_allocator)
	first_idx: u32
	if len(term_ids) > 0 {
		first_idx = term_ids[0]
		for ti in 1 ..< len(term_ids) {
			append(&offs, term_ids[ti])
		}
		append_psb_const_steps(s, &offs, const_sum)
	} else {
		first_idx = const_u32(s, 0)
		append_psb_const_steps(s, &offs, const_sum)
	}

	base_ptr := new_id(s)
	inst(&s.body, .Access_Chain, strided_ptr_ty, base_ptr, psb_ptr, const_u32(s, 0), first_idx)
	for i in 0 ..< len(offs) - 1 {
		next_ptr := new_id(s)
		inst(&s.body, .Ptr_Access_Chain, strided_ptr_ty, next_ptr, base_ptr, offs[i])
		base_ptr = next_ptr
	}

	last_off := offs[len(offs) - 1]
	ptr := new_id(s)
	words := make([dynamic]u32, 0, len(step_indices) + 4, context.temp_allocator)
	append(&words, final_ptr_ty, ptr, base_ptr, last_off)
	append(&words, ..step_indices[:])
	inst_words(&s.body, .Ptr_Access_Chain, words[:])
	return {ptr = ptr, type = cur_t, swz = swz, swz_len = swz_len}, true
}

@(private)
psb_load :: proc(s: ^Spv, ptr: u32, t: Type) -> u32 {
	if t.array > 0 {
		et := elem_type(t)
		pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, et))
		parts := make([]u32, int(t.array), context.temp_allocator)
		for &p, i in parts {
			ep := new_id(s)
			inst(&s.body, .Access_Chain, pt, ep, ptr, const_u32(s, u32(i)))
			p = psb_load(s, ep, et)
		}
		return construct(s, type_id(s, t), ..parts)
	}
	if t.base == .Struct {
		fields := struct_fields(s.u, t.strukt)
		parts := make([]u32, len(fields), context.temp_allocator)
		for f, i in fields {
			ft := ty(s.u, f.type)
			pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, ft))
			fp := new_id(s)
			inst(&s.body, .Access_Chain, pt, fp, ptr, const_u32(s, u32(i)))
			parts[i] = psb_load(s, fp, ft)
		}
		return construct(s, type_id(s, t), ..parts)
	}
	if is_matrix(t) {
		ct := column_type(t)
		pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, type_id(s, ct))
		cols: [4]u32
		for c in 0 ..< int(t.cols) {
			cp := new_id(s)
			inst(&s.body, .Access_Chain, pt, cp, ptr, const_u32(s, u32(c)))
			cols[c] = psb_load(s, cp, ct)
		}
		return construct(s, type_id(s, t), ..cols[:t.cols])
	}
	if t.base == .Bool {
		ut := with_base(t, .Uint)
		v := new_id(s)
		inst(&s.body, .Load, type_id(s, ut), v, ptr, MEM_ALIGNED, 4)
		return convert(s, v, ut, t)
	}
	v := new_id(s)
	inst(&s.body, .Load, type_id(s, t), v, ptr, MEM_ALIGNED, 4)
	return v
}

@(private)
load_psb_lvalue :: proc(s: ^Spv, lv: Spv_Psb_LV) -> u32 {
	v := psb_load(s, lv.ptr, lv.type)
	if lv.swz_len > 0 {
		return swizzle_value(s, v, lv.type, lv.swz, lv.swz_len)
	}
	return v
}

@(private)
psb_store :: proc(s: ^Spv, ptr: u32, t: Type, val: u32) {
	if t.array > 0 {
		et := elem_type(t)
		et_id := type_id(s, et)
		pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, et))
		for i in 0 ..< int(t.array) {
			ep := new_id(s)
			inst(&s.body, .Access_Chain, pt, ep, ptr, const_u32(s, u32(i)))
			psb_store(s, ep, et, extract(s, et_id, val, u32(i)))
		}
		return
	}
	if t.base == .Struct {
		for f, i in struct_fields(s.u, t.strukt) {
			ft := ty(s.u, f.type)
			pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, ft))
			fp := new_id(s)
			inst(&s.body, .Access_Chain, pt, fp, ptr, const_u32(s, u32(i)))
			psb_store(s, fp, ft, extract(s, type_id(s, ft), val, u32(i)))
		}
		return
	}
	if is_matrix(t) {
		ct := column_type(t)
		ct_id := type_id(s, ct)
		pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, ct_id)
		for c in 0 ..< int(t.cols) {
			cp := new_id(s)
			inst(&s.body, .Access_Chain, pt, cp, ptr, const_u32(s, u32(c)))
			psb_store(s, cp, ct, extract(s, ct_id, val, u32(c)))
		}
		return
	}
	inst(&s.body, .Store, ptr, val, MEM_ALIGNED, 4)
}

@(private)
store_psb_lvalue :: proc(s: ^Spv, lv: Spv_Psb_LV, val: u32) {
	if lv.swz_len == 0 || is_scalar(lv.type) {
		psb_store(s, lv.ptr, lv.type, val)
		return
	}
	sc := scalar_of(lv.type)
	st := type_id(s, sc)
	pt := ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, st)
	for k in 0 ..< lv.swz_len {
		cp := new_id(s)
		inst(&s.body, .Access_Chain, pt, cp, lv.ptr, const_u32(s, u32(lv.swz[k])))
		inst(&s.body, .Store, cp, extract(s, st, val, u32(k)), MEM_ALIGNED, 4)
	}
}

@(private)
emit_expr :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	u := s.u
	e := u.exprs[id]
	t := ty(u, e.type)
	switch e.kind {
	case .None:
		return 0
	case .Int_Lit:
		return const_i32(s, i32(e.value))
	case .Uint_Lit:
		return const_u32(s, u32(e.value))
	case .Float_Lit:
		return const_f32(s, f32(lit_f64(e)))
	case .Bool_Lit:
		return const_bits(s, .Bool, u32(e.value))
	case .Ident:
		st := u.syms[e.sym].storage
		if st == .Channel || st == .Storage_Image || st == .Push_Image {
			return s.sym_ids[e.sym]
		}
		if st == .Work_Group_Size {
			return workgroup_size_const(s)
		}
		if u.layout == .Oplat && (st == .Uniform || st == .Builtin_Uniform) {
			psb_ptr := load_push_psb_ptr(s, 0)
			fi := oplat_uniform_field_index(s, u.syms[e.sym].index)
			ptr := new_id(s)
			inst(&s.body, .Access_Chain, ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, t)), ptr, psb_ptr, const_u32(s, 0), const_u32(s, 0), const_u32(s, fi))
			return psb_load(s, ptr, t)
		}
		return load_lvalue(s, emit_lvalue(s, id))
	case .Convert:
		return convert(s, emit_expr(s, e.a), expr_type(u, e.a), t)
	case .Buffer_Load:
		if u.syms[e.sym].storage == .Push_Ptr {
			plv, _ := emit_psb_lvalue(s, id)
			return load_psb_lvalue(s, plv)
		}
		t_uint := type_id(s, T_UINT)
		idx := emit_expr(s, e.b)
		if expr_type(u, e.b).base == .Int {
			idx = unop(s, .Bitcast, t_uint, idx)
		}
		stride := buf_stride(u, t)
		base := binop_raw(s, .I_Mul, t_uint, idx, const_u32(s, u32(stride / 4)))
		return buffer_value(s, s.sym_ids[e.sym], t, base, 0)
	case .Comma:
		emit_expr(s, e.a)
		return emit_expr(s, e.b)
	case .Length:
		at := expr_type(u, e.a)
		n := at.array if is_array(at) else (i32(at.cols) if is_matrix(at) else i32(at.rows))
		return const_i32(s, n)
	case .Unary:
		v := emit_expr(s, e.a)
		tt := type_id(s, t)
		#partial switch e.op {
		case .Minus:
			if is_matrix(t) {
				return per_column(s, t, v, 0, proc(s: ^Spv, ct: u32, a, b: u32) -> u32 {return unop(s, .F_Negate, ct, a)})
			}
			return unop(s, .F_Negate if t.base == .Float else .S_Negate, tt, v)
		case .Bang:
			return unop(s, .Logical_Not, tt, v)
		case .Tilde:
			return unop(s, .Not, tt, v)
		}
		return v
	case .Binary:
		#partial switch e.op {
		case .And_And, .Or_Or:
			return emit_short_circuit(s, e)
		}
		a := emit_expr(s, e.a)
		b := emit_expr(s, e.b)
		return binop(s, e.op, a, expr_type(u, e.a), b, expr_type(u, e.b), t)
	case .Assign:
		if plv, is_psb := emit_psb_lvalue(s, e.a); is_psb {
			v := emit_expr(s, e.b)
			if e.op != .Eq {
				old := load_psb_lvalue(s, plv)
				lt := expr_type(u, e.a)
				v = binop(s, compound_op(e.op), old, lt, v, expr_type(u, e.b), lt)
			}
			store_psb_lvalue(s, plv, v)
			return v
		}
		if bp, is_buf := buf_path(u, e.a); is_buf {
			blv := emit_buf_lvalue(s, bp)
			v := emit_expr(s, e.b)
			if e.op != .Eq {
				old := load_buf_lvalue(s, blv)
				lt := expr_type(u, e.a)
				v = binop(s, compound_op(e.op), old, lt, v, expr_type(u, e.b), lt)
			}
			store_buf_lvalue(s, blv, v)
			return v
		}
		lv := emit_lvalue(s, e.a)
		v := emit_expr(s, e.b)
		if e.op != .Eq {
			old := load_lvalue(s, lv)
			lt := expr_type(u, e.a)
			v = binop(s, compound_op(e.op), old, lt, v, expr_type(u, e.b), lt)
		}
		store_lvalue(s, lv, v)
		return v
	case .Pre_Inc, .Pre_Dec, .Post_Inc, .Post_Dec:
		if plv, is_psb := emit_psb_lvalue(s, e.a); is_psb {
			old := load_psb_lvalue(s, plv)
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			nv := binop(s, .Plus if inc else .Minus, old, t, const_of(s, t.base, 1), scalar_of(t), t)
			store_psb_lvalue(s, plv, nv)
			return nv if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old
		}
		if bp, is_buf := buf_path(u, e.a); is_buf {
			blv := emit_buf_lvalue(s, bp)
			old := load_buf_lvalue(s, blv)
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			nv := binop(s, .Plus if inc else .Minus, old, t, const_of(s, t.base, 1), scalar_of(t), t)
			store_buf_lvalue(s, blv, nv)
			return nv if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old
		}
		lv := emit_lvalue(s, e.a)
		old := load_lvalue(s, lv)
		inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
		nv := binop(s, .Plus if inc else .Minus, old, t, const_of(s, t.base, 1), scalar_of(t), t)
		store_lvalue(s, lv, nv)
		return nv if e.kind == .Pre_Inc || e.kind == .Pre_Dec else old
	case .Ternary:
		cond := emit_expr(s, e.a)
		then_l, else_l, merge := new_id(s), new_id(s), new_id(s)
		inst(&s.body, .Selection_Merge, merge, 0)
		terminate(s, .Branch_Conditional, cond, then_l, else_l)
		label(s, then_l)
		a := emit_expr(s, e.b)
		a_block := s.cur_block
		terminate(s, .Branch, merge)
		label(s, else_l)
		b := emit_expr(s, e.c)
		b_block := s.cur_block
		terminate(s, .Branch, merge)
		label(s, merge)
		if t == T_VOID {
			return 0
		}
		r := new_id(s)
		inst(&s.body, .Phi, type_id(s, t), r, a, a_block, b, b_block)
		return r
	case .Index:
		if u.layout == .Oplat && u.exprs[e.a].kind == .Ident && u.exprs[e.a].sym != 0 {
			sym := u.syms[u.exprs[e.a].sym]
			if sym.storage == .Uniform || sym.storage == .Builtin_Uniform {
				at := ty(u, sym.type)
				if at.array > 0 {
					et := elem_type(at)
					psb_ptr := load_push_psb_ptr(s, 0)
					fi := oplat_uniform_field_index(s, sym.index)
					idx := emit_psb_clamped_index(s, e.b, int(at.array))
					ptr := new_id(s)
					inst(&s.body, .Access_Chain, ptr_type(s, SC_PHYSICAL_STORAGE_BUFFER, push_type_id(s, et)), ptr, psb_ptr, const_u32(s, 0), const_u32(s, 0), const_u32(s, fi), idx)
					return psb_load(s, ptr, et)
				}
			}
		}
		if plv, is_psb := emit_psb_lvalue(s, id); is_psb {
			return load_psb_lvalue(s, plv)
		}
		if addressable(u, id) {
			return load_lvalue(s, emit_lvalue(s, id))
		}
		base := emit_expr(s, e.a)
		bt := expr_type(u, e.a)
		ix := u.exprs[e.b]
		if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
			return extract(s, type_id(s, t), base, u32(ix.value))
		}
		idx := emit_expr(s, e.b)
		if is_vector(bt) {
			r := new_id(s)
			inst(&s.body, .Vector_Extract_Dynamic, type_id(s, t), r, base, idx)
			return r
		}
		// Dynamic index into an array or matrix value: through a temporary.
		tmp := local_var(s, bt)
		inst(&s.body, .Store, tmp, base)
		ptr := new_id(s)
		inst(&s.body, .Access_Chain, ptr_type(s, SC_FUNCTION, type_id(s, t)), ptr, tmp, idx)
		r := new_id(s)
		inst(&s.body, .Load, type_id(s, t), r, ptr)
		return r
	case .Field:
		if plv, is_psb := emit_psb_lvalue(s, id); is_psb {
			return load_psb_lvalue(s, plv)
		}
		if addressable(u, id) {
			return load_lvalue(s, emit_lvalue(s, id))
		}
		base := emit_expr(s, e.a)
		if e.swizzle_len > 0 {
			return swizzle_value(s, base, expr_type(u, e.a), e.swizzle, int(e.swizzle_len))
		}
		return extract(s, type_id(s, t), base, u32(e.field))
	case .Call:
		switch e.call {
		case .User:
			return emit_user_call(s, id)
		case .Builtin:
			return emit_builtin(s, id)
		case .Constructor:
			return emit_constructor(s, id)
		case .None:
		}
	}
	return 0
}

@(private)
emit_short_circuit :: proc(s: ^Spv, e: Expr) -> u32 {
	a := emit_expr(s, e.a)
	a_block := s.cur_block
	rhs_l, merge := new_id(s), new_id(s)
	inst(&s.body, .Selection_Merge, merge, 0)
	if e.op == .And_And {
		terminate(s, .Branch_Conditional, a, rhs_l, merge)
	} else {
		terminate(s, .Branch_Conditional, a, merge, rhs_l)
	}
	label(s, rhs_l)
	b := emit_expr(s, e.b)
	b_block := s.cur_block
	terminate(s, .Branch, merge)
	label(s, merge)
	r := new_id(s)
	inst(&s.body, .Phi, type_id(s, T_BOOL), r, a, a_block, b, b_block)
	return r
}

// ---- calls -----------------------------------------------------------------------------

@(private)
emit_oplat_push_u32 :: proc(s: ^Spv, sym: Sym_Id) -> u32 {
	t_uint := type_id(s, T_UINT)
	idx := s.members[sym]
	ptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, SC_PUSH_CONSTANT, t_uint), ptr, s.block_var, const_u32(s, idx))
	val := new_id(s)
	inst(&s.body, .Load, t_uint, val, ptr)
	return val
}

@(private)
emit_oplat_handle_u32 :: proc(s: ^Spv, sym: Sym_Id) -> u32 {
	if s.u.syms[sym].storage == .Param {
		return s.sym_ids[sym]
	}
	return emit_oplat_push_u32(s, sym)
}

@(private)
emit_oplat_channel_handles :: proc(s: ^Spv, sym: Sym_Id) -> (tex_u32, smp_u32: u32) {
	u := s.u
	if u.syms[sym].storage == .Param {
		v := s.sym_ids[sym]
		t_uint := type_id(s, T_UINT)
		return extract(s, t_uint, v, 0), extract(s, t_uint, v, 1)
	}
	ch := u.syms[sym].index
	return emit_oplat_push_u32(s, s.checked.push.channel_tex[ch]), emit_oplat_push_u32(s, s.checked.push.channel_smp[ch])
}

@(private)
emit_oplat_image :: proc(s: ^Spv, tex_u32: u32, arrayed: bool) -> u32 {
	t_uint := type_id(s, T_UINT)
	idx := binop_raw(s, .Bitwise_And, t_uint, tex_u32, const_u32(s, 0xFFFF))
	tbl := oplat_tex_table(s, arrayed)
	img_t := image_type(s, arrayed)
	ptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, SC_UNIFORM_CONSTANT, img_t), ptr, tbl, idx)
	img := new_id(s)
	inst(&s.body, .Load, img_t, img, ptr)
	return img
}

@(private)
emit_oplat_sampled_image :: proc(s: ^Spv, tex_u32, smp_u32: u32, arrayed: bool) -> u32 {
	t_uint := type_id(s, T_UINT)
	img := emit_oplat_image(s, tex_u32, arrayed)
	sidx := binop_raw(s, .Bitwise_And, t_uint, smp_u32, const_u32(s, 0xFFFF))
	stbl := oplat_smp_table(s)
	smp_t := sampler_type(s)
	sptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, SC_UNIFORM_CONSTANT, smp_t), sptr, stbl, sidx)
	smp := new_id(s)
	inst(&s.body, .Load, smp_t, smp, sptr)
	sampled := new_id(s)
	inst(&s.body, .Sampled_Image, sampled_image_type(s, arrayed), sampled, img, smp)
	return sampled
}

@(private)
emit_oplat_handle_u32_expr :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	if plv, is_psb := emit_psb_lvalue(s, id); is_psb {
		return load_psb_lvalue(s, plv)
	}
	return emit_oplat_handle_u32(s, s.u.exprs[id].sym)
}

@(private)
emit_oplat_pair_from_args :: proc(s: ^Spv, at: Type, argx: []Expr_Id) -> u32 {
	u := s.u
	arrayed := at == T_TEXTURE_2D_ARRAY || at == T_SAMPLER_ARRAY
	if at.base == .Texture {
		return emit_oplat_sampled_image(s, emit_oplat_handle_u32_expr(s, argx[0]), emit_oplat_handle_u32_expr(s, argx[1]), arrayed)
	}
	th, sh := emit_oplat_channel_handles(s, u.exprs[argx[0]].sym)
	return emit_oplat_sampled_image(s, th, sh, arrayed)
}

@(private)
emit_oplat_storage_image :: proc(s: ^Spv, arg: Expr_Id) -> u32 {
	t := expr_type(s.u, arg)
	raw := emit_oplat_handle_u32(s, s.u.exprs[arg].sym)
	t_uint := type_id(s, T_UINT)
	idx := binop_raw(s, .Bitwise_And, t_uint, raw, const_u32(s, 0xFFFF))
	tbl, img_t := oplat_img_table(s, image_format_of(t), image_writeonly(t))
	ptr := new_id(s)
	inst(&s.body, .Access_Chain, ptr_type(s, SC_UNIFORM_CONSTANT, img_t), ptr, tbl, idx)
	img := new_id(s)
	inst(&s.body, .Load, img_t, img, ptr)
	return img
}

@(private)
emit_oplat_img_from_arg :: proc(s: ^Spv, at: Type, arg: Expr_Id) -> u32 {
	u := s.u
	arrayed := at == T_TEXTURE_2D_ARRAY || at == T_SAMPLER_ARRAY
	if at.base == .Texture {
		return emit_oplat_image(s, emit_oplat_handle_u32_expr(s, arg), arrayed)
	}
	th, _ := emit_oplat_channel_handles(s, u.exprs[arg].sym)
	return emit_oplat_image(s, th, arrayed)
}

@(private)
emit_user_call :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	u := s.u
	f := u.exprs[id].func
	args := args_of(u, id)
	ps := fparams(u, f)
	vals := make([]u32, len(args), context.temp_allocator)
	temps := make([]u32, len(args), context.temp_allocator)
	lvs := make([]LValue, len(args), context.temp_allocator)
	buf_lvs := make([]Spv_Buf_LV, len(args), context.temp_allocator)
	is_buf_lv := make([]bool, len(args), context.temp_allocator)
	psb_lvs := make([]Spv_Psb_LV, len(args), context.temp_allocator)
	is_psb_lv := make([]bool, len(args), context.temp_allocator)
	for p, i in ps {
		pt := ty(u, p.type)
		switch {
		case is_handle(pt):
			vals[i] = emit_oplat_handle_u32_expr(s, args[i])
		case pt.base == .Image && u.layout == .Oplat:
			vals[i] = emit_oplat_handle_u32(s, u.exprs[args[i]].sym)
		case pt.base == .Sampler && u.layout == .Oplat:
			asym := u.exprs[args[i]].sym
			if u.syms[asym].storage == .Param {
				vals[i] = s.sym_ids[asym]
			} else {
				th, sh := emit_oplat_channel_handles(s, asym)
				vals[i] = construct(s, type_id(s, vec_type(.Uint, 2)), th, sh)
			}
		case pt.base == .Sampler || pt.base == .Image:
			vals[i] = s.sym_ids[u.exprs[args[i]].sym]
		case p.qual == .In:
			vals[i] = emit_expr(s, args[i])
		case:
			tmp := local_var(s, pt)
			if plv, is_psb := emit_psb_lvalue(s, args[i]); is_psb {
				psb_lvs[i] = plv
				is_psb_lv[i] = true
				if p.qual == .Inout {
					inst(&s.body, .Store, tmp, load_psb_lvalue(s, plv))
				} else {
					inst(&s.body, .Store, tmp, const_null(s, type_id(s, pt)))
				}
			} else if bp, is_buf := buf_path(u, args[i]); is_buf {
				buf_lvs[i] = emit_buf_lvalue(s, bp)
				is_buf_lv[i] = true
				if p.qual == .Inout {
					inst(&s.body, .Store, tmp, load_buf_lvalue(s, buf_lvs[i]))
				} else {
					inst(&s.body, .Store, tmp, const_null(s, type_id(s, pt)))
				}
			} else {
				lvs[i] = emit_lvalue(s, args[i])
				if p.qual == .Inout {
					inst(&s.body, .Store, tmp, load_lvalue(s, lvs[i]))
				} else {
					inst(&s.body, .Store, tmp, const_null(s, type_id(s, pt)))
				}
			}
			temps[i] = tmp
			vals[i] = tmp
		}
	}
	r := new_id(s)
	words := make([dynamic]u32, context.temp_allocator)
	append(&words, type_id(s, ty(u, u.funcs[f].ret)), r, s.func_ids[f])
	append(&words, ..vals)
	inst_words(&s.body, .Function_Call, words[:])
	for p, i in ps {
		pt := ty(u, p.type)
		if p.qual != .In && pt.base != .Sampler && pt.base != .Image {
			v := new_id(s)
			inst(&s.body, .Load, type_id(s, pt), v, temps[i])
			if is_psb_lv[i] {
				store_psb_lvalue(s, psb_lvs[i], v)
			} else if is_buf_lv[i] {
				store_buf_lvalue(s, buf_lvs[i], v)
			} else {
				store_lvalue(s, lvs[i], v)
			}
		}
	}
	return r
}

// Scalar components of a value, flattened column-major.
@(private)
components :: proc(s: ^Spv, v: u32, t: Type) -> []u32 {
	st := type_id(s, scalar_of(t))
	if is_scalar(t) {
		out := make([]u32, 1, context.temp_allocator)
		out[0] = v
		return out
	}
	if is_vector(t) {
		out := make([]u32, int(t.rows), context.temp_allocator)
		for &o, i in out {
			o = extract(s, st, v, u32(i))
		}
		return out
	}
	out := make([]u32, int(t.rows) * int(t.cols), context.temp_allocator)
	for c in 0 ..< int(t.cols) {
		for r in 0 ..< int(t.rows) {
			out[c * int(t.rows) + r] = extract(s, st, v, u32(c), u32(r))
		}
	}
	return out
}

@(private)
emit_constructor :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	u := s.u
	t := expr_type(u, id)
	tt := type_id(s, t)
	args := args_of(u, id)
	vals := make([]u32, len(args), context.temp_allocator)
	for a, i in args {
		vals[i] = emit_expr(s, a)
	}
	if t.array > 0 || t.base == .Struct {
		return construct(s, tt, ..vals)
	}
	st := scalar_of(t)
	if len(args) == 1 {
		at := expr_type(u, args[0])
		v := vals[0]
		if is_matrix(t) && is_matrix(at) {
			// Resize: overlapping components, identity elsewhere.
			ct := type_id(s, column_type(t))
			cols := make([]u32, int(t.cols), context.temp_allocator)
			for &col, c in cols {
				rows := make([]u32, int(t.rows), context.temp_allocator)
				for &r, ri in rows {
					if c < int(at.cols) && ri < int(at.rows) {
						r = extract(s, type_id(s, T_FLOAT), v, u32(c), u32(ri))
					} else {
						r = const_f32(s, 1 if c == ri else 0)
					}
				}
				col = construct(s, ct, ..rows)
			}
			return construct(s, tt, ..cols)
		}
		if is_scalar(at) {
			sv := convert(s, v, at, st)
			if is_scalar(t) {
				return sv
			}
			if is_vector(t) {
				return splat(s, sv, st, t)
			}
			// Diagonal matrix.
			ct := type_id(s, column_type(t))
			zero := const_f32(s, 0)
			cols := make([]u32, int(t.cols), context.temp_allocator)
			for &col, c in cols {
				rows := make([]u32, int(t.rows), context.temp_allocator)
				for &r, ri in rows {
					r = sv if c == ri else zero
				}
				col = construct(s, ct, ..rows)
			}
			return construct(s, tt, ..cols)
		}
		if is_scalar(t) {
			return convert(s, components(s, v, at)[0], scalar_of(at), st)
		}
		if is_vector(t) && is_vector(at) && at.rows == t.rows {
			return convert(s, v, at, t)
		}
	}
	// Flatten every argument and take the components in order.
	flat := make([dynamic]u32, context.temp_allocator)
	for a, i in args {
		at := expr_type(u, a)
		for comp in components(s, vals[i], at) {
			append(&flat, convert(s, comp, scalar_of(at), st))
		}
	}
	if is_vector(t) {
		return construct(s, tt, ..flat[:int(t.rows)])
	}
	ct := type_id(s, column_type(t))
	cols := make([]u32, int(t.cols), context.temp_allocator)
	for &col, c in cols {
		col = construct(s, ct, ..flat[c * int(t.rows):(c + 1) * int(t.rows)])
	}
	return construct(s, tt, ..cols)
}

@(private)
emit_builtin :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	u := s.u
	e := u.exprs[id]
	b := e.builtin
	if is_barrier_builtin(b) {
		#partial switch b {
		case .Barrier:
			inst(&s.body, .Control_Barrier, const_u32(s, 2), const_u32(s, 2), const_u32(s, 0x108))
		case .Memory_Barrier:
			inst(&s.body, .Memory_Barrier, const_u32(s, 1), const_u32(s, 0x948))
		case .Memory_Barrier_Shared:
			inst(&s.body, .Memory_Barrier, const_u32(s, 1), const_u32(s, 0x108))
		case .Memory_Barrier_Buffer:
			inst(&s.body, .Memory_Barrier, const_u32(s, 1), const_u32(s, 0x48))
		case .Memory_Barrier_Image:
			inst(&s.body, .Memory_Barrier, const_u32(s, 1), const_u32(s, 0x808))
		case .Group_Memory_Barrier:
			inst(&s.body, .Memory_Barrier, const_u32(s, 2), const_u32(s, 0x948))
		}
		return 0
	}
	if is_atomic_builtin(b) {
		return emit_atomic(s, id)
	}
	t := ty(u, e.type)
	rt := type_id(s, t)
	argx := args_of(u, id)
	args := make([]u32, len(argx), context.temp_allocator)
	types := make([]Type, len(argx), context.temp_allocator)
	for a, i in argx {
		types[i] = expr_type(u, a)
		if types[i].base == .Sampler || types[i].base == .Image {
			args[i] = s.sym_ids[u.exprs[a].sym]
		} else if is_handle(types[i]) {
			args[i] = 0
		} else {
			args[i] = emit_expr(s, a)
		}
	}
	at := types[0]
	for i in BUILTINS[b].broadcast {
		args[i] = splat(s, args[i], types[i], with_base(t, types[i].base))
	}
	if k := pow_int_exponent(u, argx) if b == .Pow else 0; k != 0 {
		r := args[0]
		for _ in 1 ..< k {
			r = binop_raw(s, .F_Mul, rt, r, args[0])
		}
		return r
	}
	if op := SPV_EXT_BUILTINS[b][at.base]; op != Glsl(0) {
		return ext(s, rt, op, ..args)
	}
	if op := SPV_OP_BUILTINS[b][at.base]; op != Op(0) {
		if (op == .D_Pdx_Fine || op == .D_Pdy_Fine || op == .Fwidth_Fine) && !s.derivative_control {
			inst(&s.caps, .Capability, 51) // DerivativeControl
			s.derivative_control = true
		}
		r := new_id(s)
		words := make([dynamic]u32, context.temp_allocator)
		append(&words, rt, r)
		append(&words, ..args)
		inst_words(&s.body, op, words[:])
		return r
	}
	#partial switch b {
	case .Mod:
		// GLSL: x - y * floor(x / y).
		q := binop_raw(s, .F_Div, rt, args[0], args[1])
		fq := ext(s, rt, .Floor, q)
		m := binop_raw(s, .F_Mul, rt, args[1], fq)
		return binop_raw(s, .F_Sub, rt, args[0], m)
	case .Mix_Bool:
		r := new_id(s)
		inst(&s.body, .Select, rt, r, args[2], args[1], args[0])
		return r
	case .Dot:
		if is_scalar(at) {
			return binop_raw(s, .F_Mul, rt, args[0], args[1])
		}
		return binop_raw(s, .Dot, rt, args[0], args[1])
	case .Matrix_Comp_Mult:
		return per_column(s, t, args[0], args[1], proc(s: ^Spv, ct: u32, a, b: u32) -> u32 {return binop_raw(s, .F_Mul, ct, a, b)})
	case .Texture_Lod:
		img: u32
		uv, lod := args[1], args[2]
		if u.layout == .Oplat {
			img = emit_oplat_pair_from_args(s, at, argx)
			if at.base == .Texture {
				uv, lod = args[2], args[3]
			}
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		r := new_id(s)
		inst(&s.body, .Image_Sample_Explicit_Lod, rt, r, img, uv, 0x2, lod) // Lod
		return r
	case .Texel_Fetch:
		// One texel, whatever the sampler: OpImageFetch of texel p (its
		// layer p.z) at level lod, (0, 0, 0, 0) outside the level, the
		// levels or the layers, where Vulkan leaves a fetch undefined
		// (robustImageAccess allows (0, 0, 0, 1)). The size query and the
		// fetch read only a lod and coordinates in range (0 for those that
		// are not), and the in-range mask selects the result.
		if !s.image_query {
			inst(&s.caps, .Capability, 50) // ImageQuery
			s.image_query = true
		}
		pt, lt := types[1], types[2]
		pti, lti, bt := type_id(s, pt), type_id(s, lt), type_id(s, T_BOOL)
		img: u32
		if u.layout == .Oplat {
			img = emit_oplat_img_from_arg(s, at, argx[0])
		} else {
			sampled := new_id(s)
			inst(&s.body, .Load, type_id(s, at), sampled, args[0])
			img = new_id(s)
			inst(&s.body, .Image, s.t_image[int(at == T_SAMPLER_ARRAY)], img, sampled)
		}
		levels := new_id(s)
		inst(&s.body, .Image_Query_Levels, lti, levels, img)
		// A negative int lod is out of range as a huge uint.
		lod_in := binop_raw(s, .U_Less_Than, bt, args[2], levels)
		lod := new_id(s)
		inst(&s.body, .Select, lti, lod, lod_in, args[2], const_of(s, lt.base, 0))
		// (w, h), and a sampler2DArray's layers.
		size := new_id(s)
		inst(&s.body, .Image_Query_Size_Lod, pti, size, img, lod)
		p := args[1]
		if PROFILE_RULES[u.profile].flip_y {
			// p.y counted from the level's bottom row: h - 1 - p.y.
			it := type_id(s, T_INT)
			hm1 := binop_raw(s, .I_Sub, it, extract(s, it, size, 1), const_i32(s, 1))
			y := binop_raw(s, .I_Sub, it, hm1, extract(s, it, p, 1))
			fp := new_id(s)
			inst(&s.body, .Composite_Insert, pti, fp, y, p, 1)
			p = fp
		}
		inside := binop_raw(s, .U_Less_Than, type_id(s, vec_type(.Bool, int(pt.rows))), p, size)
		pc := new_id(s)
		inst(&s.body, .Select, pti, pc, inside, p, splat_const(s, pt, 0))
		ok := binop_raw(s, .Logical_And, bt, unop(s, .All, bt, inside), lod_in)
		texel := new_id(s)
		inst(&s.body, .Image_Fetch, rt, texel, img, pc, 0x2, lod) // Lod
		r := new_id(s)
		inst(&s.body, .Select, rt, r, construct(s, type_id(s, vec_type(.Bool, 4)), ok, ok, ok, ok), texel, splat_const(s, t, 0))
		return r
	case .Texture:
		img: u32
		uv, bias := args[1], args[2]
		if u.layout == .Oplat {
			img = emit_oplat_pair_from_args(s, at, argx)
			if at.base == .Texture {
				uv, bias = args[2], args[3]
			}
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		r := new_id(s)
		inst(&s.body, .Image_Sample_Implicit_Lod, rt, r, img, uv, 0x1, bias) // Bias
		return r
	case .Texture_Grad:
		img: u32
		uv, ddx, ddy := args[1], args[2], args[3]
		if u.layout == .Oplat {
			img = emit_oplat_pair_from_args(s, at, argx)
			if at.base == .Texture {
				uv, ddx, ddy = args[2], args[3], args[4]
			}
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		r := new_id(s)
		inst(&s.body, .Image_Sample_Explicit_Lod, rt, r, img, uv, 0x4, ddx, ddy) // Grad
		return r
	case .Texture_Size:
		if !s.image_query {
			inst(&s.caps, .Capability, 50) // ImageQuery
			s.image_query = true
		}
		img: u32
		if u.layout == .Oplat {
			img = emit_oplat_img_from_arg(s, at, argx[0])
		} else {
			sampled := new_id(s)
			inst(&s.body, .Load, type_id(s, at), sampled, args[0])
			img = new_id(s)
			inst(&s.body, .Image, s.t_image[int(at == T_SAMPLER_ARRAY)], img, sampled)
		}
		r := new_id(s)
		inst(&s.body, .Image_Query_Size_Lod, rt, r, img, args[1])
		return r
	case .Image_Load:
		img: u32
		if u.layout == .Oplat {
			img = emit_oplat_storage_image(s, argx[0])
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		r := new_id(s)
		inst(&s.body, .Image_Read, rt, r, img, args[1])
		return r
	case .Image_Store:
		img: u32
		if u.layout == .Oplat {
			img = emit_oplat_storage_image(s, argx[0])
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		inst(&s.body, .Image_Write, img, args[1], args[2])
		return 0
	case .Image_Size:
		if !s.image_query {
			inst(&s.caps, .Capability, 50) // ImageQuery
			s.image_query = true
		}
		img: u32
		if u.layout == .Oplat {
			img = emit_oplat_storage_image(s, argx[0])
		} else {
			img = new_id(s)
			inst(&s.body, .Load, type_id(s, at), img, args[0])
		}
		r := new_id(s)
		inst(&s.body, .Image_Query_Size, rt, r, img)
		return r
	}
	return 0
}

@(private)
emit_atomic :: proc(s: ^Spv, id: Expr_Id) -> u32 {
	u := s.u
	e := u.exprs[id]
	b := e.builtin
	t := ty(u, e.type)
	signed := t.base == .Int
	argx := args_of(u, id)
	ptr: u32
	pointee_uint := false
	if plv, is_psb := emit_psb_lvalue(s, argx[0]); is_psb {
		ptr = plv.ptr
	} else if bp, is_buf := buf_path(u, argx[0]); is_buf {
		blv := emit_buf_lvalue(s, bp)
		w := blv.base_word
		if bp.swz_len == 1 {
			w = binop_raw(s, .I_Add, type_id(s, T_UINT), w, const_u32(s, u32(bp.swz[0])))
		}
		ptr = new_id(s)
		inst(&s.body, .Access_Chain, ptr_type(s, blv.sc, type_id(s, T_UINT)), ptr, blv.buf_var, const_u32(s, 0), w)
		pointee_uint = true
	} else {
		lv := emit_lvalue(s, argx[0])
		if lv.swz_len == 1 && !is_scalar(lv.type) {
			lv = chain(s, lv, const_u32(s, u32(lv.swz[0])), scalar_of(lv.type))
		}
		ptr = lv.ptr
	}
	t_uint := type_id(s, T_UINT)
	op_rt := t_uint if pointee_uint && signed else type_id(s, t)
	scope := const_u32(s, 1)
	sem := const_u32(s, 0)
	r := new_id(s)
	if b == .Atomic_Comp_Swap {
		cmp_val := emit_expr(s, argx[1])
		data_val := emit_expr(s, argx[2])
		if pointee_uint && signed {
			cmp_val = unop(s, .Bitcast, t_uint, cmp_val)
			data_val = unop(s, .Bitcast, t_uint, data_val)
		}
		inst(&s.body, .Atomic_Compare_Exchange, op_rt, r, ptr, scope, sem, sem, data_val, cmp_val)
	} else {
		data_val := emit_expr(s, argx[1])
		if pointee_uint && signed {
			data_val = unop(s, .Bitcast, t_uint, data_val)
		}
		op: Op
		#partial switch b {
		case .Atomic_Add:
			op = .Atomic_I_Add
		case .Atomic_Min:
			op = .Atomic_S_Min if signed else .Atomic_U_Min
		case .Atomic_Max:
			op = .Atomic_S_Max if signed else .Atomic_U_Max
		case .Atomic_And:
			op = .Atomic_And
		case .Atomic_Or:
			op = .Atomic_Or
		case .Atomic_Xor:
			op = .Atomic_Xor
		case .Atomic_Exchange:
			op = .Atomic_Exchange
		}
		inst(&s.body, op, op_rt, r, ptr, scope, sem, data_val)
	}
	if pointee_uint && signed {
		r = unop(s, .Bitcast, type_id(s, T_INT), r)
	}
	return r
}

// The GLSL.std.450 instruction each built-in is, by its first argument's
// base. Arguments in BUILTINS' broadcast sets are splatted first.
@(rodata)
SPV_EXT_BUILTINS := #partial [Builtin][Base]Glsl {
	.Radians     = #partial {.Float = .Radians},
	.Degrees     = #partial {.Float = .Degrees},
	.Sin         = #partial {.Float = .Sin},
	.Cos         = #partial {.Float = .Cos},
	.Tan         = #partial {.Float = .Tan},
	.Asin        = #partial {.Float = .Asin},
	.Acos        = #partial {.Float = .Acos},
	.Atan        = #partial {.Float = .Atan},
	.Atan2       = #partial {.Float = .Atan2},
	.Sinh        = #partial {.Float = .Sinh},
	.Cosh        = #partial {.Float = .Cosh},
	.Tanh        = #partial {.Float = .Tanh},
	.Asinh       = #partial {.Float = .Asinh},
	.Acosh       = #partial {.Float = .Acosh},
	.Atanh       = #partial {.Float = .Atanh},
	.Pow         = #partial {.Float = .Pow},
	.Exp         = #partial {.Float = .Exp},
	.Log         = #partial {.Float = .Log},
	.Exp2        = #partial {.Float = .Exp2},
	.Log2        = #partial {.Float = .Log2},
	.Sqrt        = #partial {.Float = .Sqrt},
	.Inversesqrt = #partial {.Float = .Inverse_Sqrt},
	.Floor       = #partial {.Float = .Floor},
	.Ceil        = #partial {.Float = .Ceil},
	.Fract       = #partial {.Float = .Fract},
	.Trunc       = #partial {.Float = .Trunc},
	.Round       = #partial {.Float = .Round},
	.Round_Even  = #partial {.Float = .Round_Even},
	.Normalize   = #partial {.Float = .Normalize},
	.Abs         = #partial {.Float = .F_Abs, .Int = .S_Abs},
	.Sign        = #partial {.Float = .F_Sign, .Int = .S_Sign},
	.Min         = #partial {.Float = .F_Min, .Int = .S_Min, .Uint = .U_Min},
	.Max         = #partial {.Float = .F_Max, .Int = .S_Max, .Uint = .U_Max},
	.Clamp       = #partial {.Float = .F_Clamp, .Int = .S_Clamp, .Uint = .U_Clamp},
	.Mix         = #partial {.Float = .F_Mix},
	.Step        = #partial {.Float = .Step},
	.Smoothstep  = #partial {.Float = .Smooth_Step},
	.Length      = #partial {.Float = .Length},
	.Distance    = #partial {.Float = .Distance},
	.Cross       = #partial {.Float = .Cross},
	.Faceforward = #partial {.Float = .Face_Forward},
	.Reflect     = #partial {.Float = .Reflect},
	.Refract     = #partial {.Float = .Refract},
	.Determinant = #partial {.Float = .Determinant},
	.Inverse     = #partial {.Float = .Inverse},
}

// The core instruction each remaining built-in is, by its first argument's
// base. The rest are emitted by hand above.
@(rodata)
SPV_OP_BUILTINS := #partial [Builtin][Base]Op {
	.Isnan              = #partial {.Float = .Is_Nan},
	.Isinf              = #partial {.Float = .Is_Inf},
	.Outer_Product      = #partial {.Float = .Outer_Product},
	.Transpose          = #partial {.Float = .Transpose},
	.Less_Than          = #partial {.Float = .F_Ord_Less_Than, .Int = .S_Less_Than, .Uint = .U_Less_Than},
	.Less_Than_Equal    = #partial {.Float = .F_Ord_Less_Than_Equal, .Int = .S_Less_Than_Equal, .Uint = .U_Less_Than_Equal},
	.Greater_Than       = #partial {.Float = .F_Ord_Greater_Than, .Int = .S_Greater_Than, .Uint = .U_Greater_Than},
	.Greater_Than_Equal = #partial {.Float = .F_Ord_Greater_Than_Equal, .Int = .S_Greater_Than_Equal, .Uint = .U_Greater_Than_Equal},
	.Equal              = #partial {.Float = .F_Ord_Equal, .Int = .I_Equal, .Uint = .I_Equal, .Bool = .Logical_Equal},
	.Not_Equal          = #partial {.Float = .F_Unord_Not_Equal, .Int = .I_Not_Equal, .Uint = .I_Not_Equal, .Bool = .Logical_Not_Equal},
	.Any                = #partial {.Bool = .Any},
	.All                = #partial {.Bool = .All},
	.Not                = #partial {.Bool = .Logical_Not},
	// Fine (per row and column of the quad), as the interpreter's: a
	// driver may take plain OpDPdx coarse.
	.Dfdx               = #partial {.Float = .D_Pdx_Fine},
	.Dfdy               = #partial {.Float = .D_Pdy_Fine},
	.Fwidth             = #partial {.Float = .Fwidth_Fine},
	.Float_Bits_To_Int  = #partial {.Float = .Bitcast},
	.Float_Bits_To_Uint = #partial {.Float = .Bitcast},
	.Int_Bits_To_Float  = #partial {.Int = .Bitcast},
	.Uint_Bits_To_Float = #partial {.Uint = .Bitcast},
}
