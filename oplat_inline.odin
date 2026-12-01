package oksl

import "core:slice"

@(private)
Oplat_Inline_Kind :: enum u8 {
	None,
	Push,
	Int,
}

@(private)
Oplat_Inline_Fn :: struct {
	kind:         Oplat_Inline_Kind,
	ret_expr:     Expr_Id,
	ret_type:     Type_Id,
	param_syms:   []Sym_Id,
	param_types:  []Type_Id,
	param_uses:   []int,
	param_in_idx: []bool,
}

@(private)
expr_has_push_ptr :: proc(u: ^Unit, id: Expr_Id) -> bool {
	if id == 0 {
		return false
	}
	found := false
	walk_expr(u, id, proc(u: ^Unit, eid: Expr_Id, user: rawptr) {
		fp := (^bool)(user)
		if fp^ {
			return
		}
		e := u.exprs[eid]
		if e.kind == .Buffer_Load && u.syms[e.sym].storage == .Push_Ptr {
			fp^ = true
		}
	}, &found)
	return found
}

@(private)
is_duplicable_pure_expr :: proc(u: ^Unit, id: Expr_Id) -> bool {
	if id == 0 {
		return false
	}
	e := u.exprs[id]
	#partial switch e.kind {
	case .Int_Lit, .Uint_Lit, .Float_Lit, .Bool_Lit:
		return true
	case .Ident:
		st := u.syms[e.sym].storage
		return st == .Local || st == .Param || st == .Global
	case .Unary, .Convert, .Length, .Field:
		return is_duplicable_pure_expr(u, e.a)
	case .Binary:
		return is_duplicable_pure_expr(u, e.a) && is_duplicable_pure_expr(u, e.b)
	case .Call:
		if e.call == .Constructor {
			for a in list(u, e.args) {
				if !is_duplicable_pure_expr(u, Expr_Id(a)) {
					return false
				}
			}
			return true
		}
	}
	return false
}

@(private)
count_param_uses :: proc(u: ^Unit, id: Expr_Id, syms: []Sym_Id, uses: []int) {
	if id == 0 {
		return
	}
	e := u.exprs[id]
	if e.kind == .Ident {
		for s, i in syms {
			if e.sym == s {
				uses[i] += 1
				break
			}
		}
	}
	count_param_uses(u, e.a, syms, uses)
	count_param_uses(u, e.b, syms, uses)
	count_param_uses(u, e.c, syms, uses)
	for a in list(u, e.args) {
		count_param_uses(u, Expr_Id(a), syms, uses)
	}
}

@(private)
mark_params_in_push_idx :: proc(u: ^Unit, id: Expr_Id, in_idx: bool, syms: []Sym_Id, flags: []bool) {
	if id == 0 {
		return
	}
	e := u.exprs[id]
	if e.kind == .Ident && in_idx {
		for s, i in syms {
			if e.sym == s {
				flags[i] = true
				break
			}
		}
		return
	}
	if e.kind == .Buffer_Load {
		mark_params_in_push_idx(u, e.a, false, syms, flags)
		mark_params_in_push_idx(u, e.b, u.syms[e.sym].storage == .Push_Ptr, syms, flags)
		return
	}
	sub_idx := in_idx && (e.kind == .Binary || e.kind == .Unary || e.kind == .Convert || (e.kind == .Call && e.call == .Constructor))
	mark_params_in_push_idx(u, e.a, sub_idx, syms, flags)
	mark_params_in_push_idx(u, e.b, sub_idx, syms, flags)
	mark_params_in_push_idx(u, e.c, false, syms, flags)
	for a in list(u, e.args) {
		mark_params_in_push_idx(u, Expr_Id(a), sub_idx, syms, flags)
	}
}

@(private)
clone_expr_subst :: proc(u: ^Unit, c: ^Checked, id: Expr_Id, syms: []Sym_Id, args: []Expr_Id) -> Expr_Id {
	if id == 0 {
		return 0
	}
	e := u.exprs[id]
	if e.kind == .Ident && len(syms) > 0 {
		for s, i in syms {
			if e.sym == s {
				cloned := clone_expr_subst(u, c, args[i], nil, nil)
				if u.exprs[cloned].type != e.type {
					nid := Expr_Id(len(u.exprs))
					append(&u.exprs, Expr{kind = .Convert, pos = e.pos, type = e.type, a = cloned})
					return nid
				}
				return cloned
			}
		}
	}
	ne := e
	ne.a = clone_expr_subst(u, c, e.a, syms, args)
	ne.b = clone_expr_subst(u, c, e.b, syms, args)
	ne.c = clone_expr_subst(u, c, e.c, syms, args)
	if e.args.count > 0 {
		orig := slice.clone(u.ids[e.args.start:][:e.args.count], context.temp_allocator)
		new_args := make([]u32, len(orig), context.temp_allocator)
		for aid, i in orig {
			new_args[i] = u32(clone_expr_subst(u, c, Expr_Id(aid), syms, args))
		}
		start := u32(len(u.ids))
		append(&u.ids, ..new_args)
		ne.args = {start = start, count = u32(len(new_args))}
	}
	nid := Expr_Id(len(u.exprs))
	append(&u.exprs, ne)
	if ref, ok := c.oplat_handle_exprs[id]; ok {
		c.oplat_handle_exprs[nid] = ref
	}
	return nid
}

@(private)
rewrite_inline_expr :: proc(u: ^Unit, c: ^Checked, may_discard: []bool, helpers: []Oplat_Inline_Fn, id: Expr_Id, in_psb_idx: bool) -> Expr_Id {
	if id == 0 {
		return 0
	}
	e := u.exprs[id]
	#partial switch e.kind {
	case .Buffer_Load:
		e.a = rewrite_inline_expr(u, c, may_discard, helpers, e.a, false)
		e.b = rewrite_inline_expr(u, c, may_discard, helpers, e.b, u.syms[e.sym].storage == .Push_Ptr)
		u.exprs[id] = e
		return id
	case .Call:
		if e.call == .User && e.func != 0 && int(e.func) < len(helpers) {
			h := helpers[e.func]
			n := int(e.args.count)
			for i in 0 ..< n {
				aid := Expr_Id(u.ids[int(e.args.start) + i])
				arg_in_idx := false
				if h.kind == .Push && i < len(h.param_in_idx) {
					arg_in_idx = h.param_in_idx[i]
				} else if h.kind == .Int && in_psb_idx {
					arg_in_idx = true
				}
				// Not inline in the assignment below: rewrite_inline_expr can append to u.ids
				// (through clone_expr_subst), moving the backing array after LHS indexing.
				rewritten := rewrite_inline_expr(u, c, may_discard, helpers, aid, arg_in_idx)
				u.ids[int(e.args.start) + i] = u32(rewritten)
			}
			eligible := h.kind == .Push || (h.kind == .Int && in_psb_idx)
			if eligible && n == len(h.param_syms) {
				args := make([]Expr_Id, n, context.temp_allocator)
				can_inline := true
				for i in 0 ..< n {
					aid := Expr_Id(u.ids[int(e.args.start) + i])
					args[i] = aid
					if may_write(u, aid) || expr_may_discard(u, may_discard, aid) {
						can_inline = false
						break
					}
					if h.param_uses[i] > 1 && !is_duplicable_pure_expr(u, aid) {
						can_inline = false
						break
					}
				}
				if can_inline {
					// Ensure each argument matches the parameter's declared type.
					typed_args := make([]Expr_Id, n, context.temp_allocator)
					for i in 0 ..< n {
						aid := args[i]
						if u.exprs[aid].type != h.param_types[i] {
							cid := Expr_Id(len(u.exprs))
							append(&u.exprs, Expr{kind = .Convert, pos = u.exprs[aid].pos, type = h.param_types[i], a = aid})
							typed_args[i] = cid
						} else {
							typed_args[i] = aid
						}
					}
					res := clone_expr_subst(u, c, h.ret_expr, h.param_syms, typed_args)
					if u.exprs[res].type != h.ret_type {
						cid := Expr_Id(len(u.exprs))
						append(&u.exprs, Expr{kind = .Convert, pos = e.pos, type = h.ret_type, a = res})
						res = cid
					}
					return res
				}
			}
			return id
		}
		if e.args.count > 0 {
			arg_in_idx := in_psb_idx && e.call == .Constructor
			for i in 0 ..< int(e.args.count) {
				aid := Expr_Id(u.ids[int(e.args.start) + i])
				// Not inline in the assignment below: rewrite_inline_expr can append to u.ids
				// (through clone_expr_subst), moving the backing array after LHS indexing.
				rewritten := rewrite_inline_expr(u, c, may_discard, helpers, aid, arg_in_idx)
				u.ids[int(e.args.start) + i] = u32(rewritten)
			}
		}
		return id
	}
	sub_idx := in_psb_idx && (e.kind == .Binary || e.kind == .Unary || e.kind == .Convert)
	e.a = rewrite_inline_expr(u, c, may_discard, helpers, e.a, sub_idx)
	e.b = rewrite_inline_expr(u, c, may_discard, helpers, e.b, sub_idx)
	e.c = rewrite_inline_expr(u, c, may_discard, helpers, e.c, false)
	u.exprs[id] = e
	return id
}

@(private)
rewrite_inline_stmt :: proc(u: ^Unit, c: ^Checked, may_discard: []bool, helpers: []Oplat_Inline_Fn, sid: Stmt_Id) {
	if sid == 0 {
		return
	}
	st := u.stmts[sid]
	for i in 0 ..< int(st.body.count) {
		rewrite_inline_stmt(u, c, may_discard, helpers, Stmt_Id(u.ids[int(st.body.start) + i]))
	}
	for i in 0 ..< int(st.decls.count) {
		d := u.ids[int(st.decls.start) + i]
		init := rewrite_inline_expr(u, c, may_discard, helpers, u.vars[d].init, false)
		u.vars[d].init = init
	}
	st.expr = rewrite_inline_expr(u, c, may_discard, helpers, st.expr, false)
	rewrite_inline_stmt(u, c, may_discard, helpers, st.init)
	st.step = rewrite_inline_expr(u, c, may_discard, helpers, st.step, false)
	rewrite_inline_stmt(u, c, may_discard, helpers, st.then_)
	rewrite_inline_stmt(u, c, may_discard, helpers, st.else_)
	u.stmts[sid] = st
}

// Rewrites calls to single-return pure `.Push_Ptr` helpers (and scalar
// int/uint helpers inside pointer indices) bottom-up across `u`, exposing full
// index expressions at every pointer subscript before SPIR-V and MSL emission.
@(private)
inline_oplat_ptr_helpers :: proc(u: ^Unit, c: ^Checked) {
	if len(u.funcs) == 0 || len(c.funcs) == 0 {
		return
	}
	may_discard := make([]bool, len(u.funcs), context.temp_allocator)
	for f in c.funcs {
		body := u.func_decls[u.funcs[f].decl].body
		if body != 0 && stmt_may_discard(u, may_discard, body) {
			may_discard[f] = true
		}
	}
	helpers := make([]Oplat_Inline_Fn, len(u.funcs), context.temp_allocator)
	// `c.funcs` is callees-first, entry last (acyclic, recursion rejected).
	for f in c.funcs {
		fn := u.funcs[f]
		if !fn.defined || fn.decl == 0 {
			continue
		}
		body_id := u.func_decls[fn.decl].body
		if body_id == 0 {
			continue
		}
		rewrite_inline_stmt(u, c, may_discard, helpers, body_id)
		if f == c.entry || fn.writes_state || may_discard[f] {
			continue
		}
		body := u.stmts[body_id]
		if body.kind != .Block || body.body.count != 1 {
			continue
		}
		ret_st := u.stmts[Stmt_Id(u.ids[body.body.start])]
		if ret_st.kind != .Return || ret_st.expr == 0 || may_write(u, ret_st.expr) {
			continue
		}
		ps := fparams(u, f)
		params_ok := true
		for p in ps {
			pt := ty(u, p.type)
			if p.qual != .In || is_handle(pt) || pt.base == .Sampler || pt.base == .Image {
				params_ok = false
				break
			}
		}
		if !params_ok {
			continue
		}
		kind := Oplat_Inline_Kind.None
		if expr_has_push_ptr(u, ret_st.expr) {
			kind = .Push
		} else if rt := ty(u, fn.ret); is_scalar(rt) && (rt.base == .Int || rt.base == .Uint) {
			kind = .Int
		}
		if kind == .None {
			continue
		}
		ksyms := make([]Sym_Id, len(ps), context.temp_allocator)
		ktypes := make([]Type_Id, len(ps), context.temp_allocator)
		kuses := make([]int, len(ps), context.temp_allocator)
		kin_idx := make([]bool, len(ps), context.temp_allocator)
		for p, i in ps {
			ksyms[i] = p.sym
			ktypes[i] = p.type
		}
		count_param_uses(u, ret_st.expr, ksyms, kuses)
		if kind == .Push {
			mark_params_in_push_idx(u, ret_st.expr, false, ksyms, kin_idx)
		}
		helpers[f] = {
			kind         = kind,
			ret_expr     = ret_st.expr,
			ret_type     = fn.ret,
			param_syms   = ksyms,
			param_types  = ktypes,
			param_uses   = kuses,
			param_in_idx = kin_idx,
		}
	}
}

// Evaluates a scalar integer constant expression as its wrapped 32-bit pattern.
@(private)
psb_const_i32 :: proc(u: ^Unit, id: Expr_Id) -> (i32, bool) {
	if id == 0 {
		return 0, false
	}
	e := u.exprs[id]
	t := expr_type(u, id)
	if !is_scalar(t) || (t.base != .Int && t.base != .Uint) {
		return 0, false
	}
	#partial switch e.kind {
	case .Int_Lit, .Uint_Lit:
		return i32(u32(e.value)), true
	case .Ident:
		if sym := u.syms[e.sym]; sym.const_ok {
			return i32(sym.const_bits), true
		}
	case .Convert:
		return psb_const_i32(u, e.a)
	case .Call:
		if e.call == .Constructor && e.args.count == 1 {
			return psb_const_i32(u, Expr_Id(u.ids[e.args.start]))
		}
	case .Unary:
		if e.op == .Minus {
			if a, ok := psb_const_i32(u, e.a); ok {
				return i32(-u32(a)), true
			}
		}
	case .Binary:
		if a, aok := psb_const_i32(u, e.a); aok {
			if b, bok := psb_const_i32(u, e.b); bok {
				#partial switch e.op {
				case .Plus:  return i32(u32(a) + u32(b)), true
				case .Minus: return i32(u32(a) - u32(b)), true
				case .Star:  return i32(u32(a) * u32(b)), true
				}
			}
		}
	}
	return 0, false
}

// Flattens scalar integer `+` and `- const` inside a `.Oplat` pointer subscript
// into dynamic 32-bit terms plus a constant element offset.
@(private)
collect_psb_add_terms :: proc(u: ^Unit, id: Expr_Id, terms: ^[dynamic]Expr_Id, const_sum: ^i64) {
	if id == 0 {
		return
	}
	if k, ok := psb_const_i32(u, id); ok {
		const_sum^ += i64(k)
		return
	}
	e := u.exprs[id]
	t := expr_type(u, id)
	if is_scalar(t) && (t.base == .Int || t.base == .Uint) {
		#partial switch e.kind {
		case .Convert:
			st := expr_type(u, e.a)
			if is_scalar(st) && (st.base == .Int || st.base == .Uint) {
				collect_psb_add_terms(u, e.a, terms, const_sum)
				return
			}
		case .Call:
			if e.call == .Constructor && e.args.count == 1 {
				aid := Expr_Id(u.ids[e.args.start])
				st := expr_type(u, aid)
				if is_scalar(st) && (st.base == .Int || st.base == .Uint) {
					collect_psb_add_terms(u, aid, terms, const_sum)
					return
				}
			}
		case .Binary:
			if e.op == .Plus {
				collect_psb_add_terms(u, e.a, terms, const_sum)
				collect_psb_add_terms(u, e.b, terms, const_sum)
				return
			}
			if e.op == .Minus {
				if k, ok := psb_const_i32(u, e.b); ok {
					collect_psb_add_terms(u, e.a, terms, const_sum)
					const_sum^ -= i64(k)
					return
				}
			}
		}
	}
	append(terms, id)
}
