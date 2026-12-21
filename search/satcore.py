"""OR-Tools CP-SAT のソルバー本体（cp_model_helper）を直接使う、小さな入り口。

ふつうは `from ortools.sat.python import cp_model` を使う。ただし、その Python 側の入り口は
起動時に必ず pandas を読み込む。このリポジトリを使っている Windows の PC では、スマート アプリ
コントロールが pandas の DLL（pandas/_libs/testing）を止めるため、cp_model が読み込めない
（2026年12月12日から）。ソルバー本体（C++ の部分）は止められていない。

そこで、satship.py などが使う機能だけを、cp_model と同じ名前で用意した。pandas も、
止められたファイルも読み込まない。cp_model が使える環境（クラウドの Linux など）では、
satship.py は cp_model をそのまま使う。

用意した機能: NewBoolVar, NewIntVar, NewConstant, Add（==、!=、<=、>=、OnlyEnforceIf）,
AddAllowedAssignments, AddBoolOr, Not, CpSolver（Solve, StatusName, Value, parameters）
"""
from ortools.sat.python import cp_model_helper as _h

_INT_MIN, _INT_MAX = -(2 ** 62), 2 ** 62
_STATUS = {0: "UNKNOWN", 1: "MODEL_INVALID", 2: "FEASIBLE", 3: "INFEASIBLE", 4: "OPTIMAL"}


class _Lin:
    """線形式 sum(coef * var) + const"""

    def __init__(self, terms=None, const=0):
        self.terms, self.const = dict(terms or {}), const

    @staticmethod
    def of(x):
        if isinstance(x, _Lin):
            return x
        if isinstance(x, _Var):
            return _Lin({x.index: 1})
        return _Lin(const=int(x))

    def __add__(self, o):
        o = _Lin.of(o); t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0) + v
        return _Lin(t, self.const + o.const)

    __radd__ = __add__

    def __sub__(self, o):
        o = _Lin.of(o)
        return self + _Lin({k: -v for k, v in o.terms.items()}, -o.const)

    def __eq__(self, o):
        return _Rel(self - o, "==")

    def __ne__(self, o):
        return _Rel(self - o, "!=")

    def __le__(self, o):
        return _Rel(self - o, "<=")

    def __ge__(self, o):
        return _Rel(self - o, ">=")

    __hash__ = object.__hash__


class _Var(_Lin):
    def __init__(self, model, index):
        self.model, self.index = model, index
        super().__init__({index: 1})

    def Not(self):
        return _NotVar(self)


class _NotVar:
    def __init__(self, var):
        self.var = var
        self.index = -var.index - 1   # CP-SAT の否定リテラルの番号

    def Not(self):
        return self.var


class _Rel:
    def __init__(self, lin, op):
        self.lin, self.op = lin, op


def _lit(x):
    return x.index


class _Ct:
    def __init__(self, proto):
        self.proto = proto

    def OnlyEnforceIf(self, *lits):
        for l in lits:
            for x in (l if isinstance(l, (list, tuple)) else [l]):
                self.proto.enforcement_literal.append(_lit(x))
        return self


class CpModel:
    def __init__(self):
        self.proto = _h.CpModelProto()

    def NewIntVar(self, lb, ub, name=""):
        v = self.proto.variables.add()
        v.domain.extend([int(lb), int(ub)])
        return _Var(self, len(self.proto.variables) - 1)

    def NewBoolVar(self, name=""):
        return self.NewIntVar(0, 1, name)

    def NewConstant(self, value):
        return self.NewIntVar(value, value)

    def Add(self, rel):
        c = self.proto.constraints.add()
        lin = rel.lin
        for k, v in lin.terms.items():
            if v:
                c.linear.vars.append(k); c.linear.coeffs.append(v)
        r = -lin.const
        if rel.op == "==":
            c.linear.domain.extend([r, r])
        elif rel.op == "<=":
            c.linear.domain.extend([_INT_MIN, r])
        elif rel.op == ">=":
            c.linear.domain.extend([r, _INT_MAX])
        else:
            c.linear.domain.extend([_INT_MIN, r - 1, r + 1, _INT_MAX])
        return _Ct(c)

    def AddAllowedAssignments(self, variables, tuples):
        c = self.proto.constraints.add()
        for v in variables:
            c.table.vars.append(v.index)
        for t in tuples:
            c.table.values.extend([int(x) for x in t])
        return _Ct(c)

    def AddBoolOr(self, lits):
        c = self.proto.constraints.add()
        c.bool_or.literals.extend([_lit(x) for x in lits])
        return _Ct(c)


class _Params:
    def __init__(self):
        self.max_time_in_seconds = None
        self.num_workers = None


class CpSolver:
    def __init__(self):
        self.parameters = _Params()
        self.response = None

    def Solve(self, model):
        p = _h.SatParameters()
        if self.parameters.max_time_in_seconds is not None:
            p.max_time_in_seconds = float(self.parameters.max_time_in_seconds)
        if self.parameters.num_workers is not None:
            p.num_workers = int(self.parameters.num_workers)
        for k, v in vars(self.parameters).items():   # そのほかの SatParameters の項目もそのまま渡す
            if k not in ("max_time_in_seconds", "num_workers") and v is not None:
                setattr(p, k, v)
        w = _h.SolveWrapper()
        w.set_parameters(p)
        self.response = w.solve(model.proto)
        return int(self.response.status)

    def StatusName(self, status=None):
        return _STATUS.get(int(self.response.status if status is None else status), "UNKNOWN")

    def Value(self, v):
        x = self.response.solution[v.var.index if isinstance(v, _NotVar) else v.index]
        return 1 - x if isinstance(v, _NotVar) else x
