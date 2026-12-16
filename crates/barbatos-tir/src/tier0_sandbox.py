import ast, bisect, calendar, cmath, collections, contextlib, copy, csv, dataclasses, datetime
import decimal, enum, fractions, functools, heapq, io, itertools, json, math
import random, re, resource, sqlite3, statistics, string, sys, typing

def _enforce_rlimit(res, limit):
    soft, hard = resource.getrlimit(res)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(res, (limit, limit))

# Fail closed if CPU or file-size limits cannot be enforced.
_enforce_rlimit(resource.RLIMIT_CPU, 5)
_enforce_rlimit(resource.RLIMIT_FSIZE, 0)
for _res_name, _lim in (
    ("RLIMIT_AS", 512 * 1024 * 1024),
    ("RLIMIT_NOFILE", 32),
    ("RLIMIT_CORE", 0),
):
    _res = getattr(resource, _res_name, None)
    if _res is not None:
        try:
            _enforce_rlimit(_res, _lim)
        except Exception:
            pass

_ALLOWED_STD = {
    "bisect": bisect, "calendar": calendar, "cmath": cmath, "collections": collections,
    "copy": copy, "csv": csv, "dataclasses": dataclasses, "datetime": datetime,
    "decimal": decimal, "enum": enum, "fractions": fractions, "functools": functools,
    "heapq": heapq, "itertools": itertools, "json": json, "math": math,
    "random": random, "re": re, "statistics": statistics,
    "string": string, "typing": typing,
}

_BLOCKED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview",
    "type", "object", "super", "help", "__import__", "FileIO", "open_code",
})

class _SafeAstValidator(ast.NodeVisitor):
    def _check_ident(self, name, kind):
        if not isinstance(name, str) or not name.isascii():
            raise ValueError(f"non-ASCII {kind} {name!r} is not allowed in Tier-0 calc sandbox")
        if name.startswith("_"):
            raise ValueError(f"private/dunder {kind} {name!r} is not allowed in Tier-0 calc sandbox")
        if name in _BLOCKED_NAMES:
            raise ValueError(f"{kind} {name!r} is not allowed in Tier-0 calc sandbox")

    def visit_Name(self, node):
        self._check_ident(node.id, "name")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if not isinstance(node.attr, str) or not node.attr.isascii():
            raise ValueError(f"non-ASCII attribute {node.attr!r} is not allowed in Tier-0 calc sandbox")
        if node.attr.startswith("_") or node.attr in ("format_map", "FileIO", "open_code"):
            raise ValueError(f"attribute {node.attr!r} is not allowed in Tier-0 calc sandbox")
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if not alias.name.isascii() or any(p.startswith("_") for p in alias.name.split(".")):
                raise ImportError(f"module {alias.name!r} is not allowed in Tier-0 calc sandbox")
            root = alias.name.split(".")[0]
            if root not in _ALLOWED_STD:
                raise ImportError(f"module {alias.name!r} is not allowed in Tier-0 calc sandbox")
            if alias.asname is not None:
                self._check_ident(alias.asname, "import alias")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level != 0:
            raise ImportError("relative imports are not allowed in Tier-0 calc sandbox")
        mod = node.module or ""
        if not mod or not mod.isascii() or any(p.startswith("_") for p in mod.split(".")):
            raise ImportError(f"module {mod!r} is not allowed in Tier-0 calc sandbox")
        root = mod.split(".")[0]
        if root not in _ALLOWED_STD:
            raise ImportError(f"module {mod!r} is not allowed in Tier-0 calc sandbox")
        for alias in node.names:
            if alias.name == "*":
                raise ImportError("wildcard imports are not allowed in Tier-0 calc sandbox")
            self._check_ident(alias.name, "imported name")
            if alias.asname is not None:
                self._check_ident(alias.asname, "import alias")
        self.generic_visit(node)

    def visit_Global(self, node):
        for n in node.names:
            self._check_ident(n, "global name")
        self.generic_visit(node)

    def visit_Nonlocal(self, node):
        for n in node.names:
            self._check_ident(n, "nonlocal name")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self._check_ident(node.name, "function name")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self._check_ident(node.name, "function name")
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self._check_ident(node.name, "class name")
        self.generic_visit(node)

    def visit_arg(self, node):
        self._check_ident(node.arg, "argument name")
        self.generic_visit(node)

    def visit_keyword(self, node):
        if node.arg is not None:
            self._check_ident(node.arg, "keyword argument")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.name is not None:
            self._check_ident(node.name, "exception variable")
        self.generic_visit(node)

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("relative imports are not allowed")
    if not isinstance(name, str) or not name.isascii():
        raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")
    parts = name.split(".")
    if any(p.startswith("_") for p in parts):
        raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")
    for item in (fromlist or ()):
        if not isinstance(item, str) or not item.isascii() or item.startswith("_") or item == "*":
            raise ImportError(f"import of {item!r} is not allowed in Tier-0 calc sandbox")
    root = parts[0]
    if root in _ALLOWED_STD:
        return _ALLOWED_STD[root]
    raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")

def _safe_hasattr(obj, name):
    if not isinstance(name, str) or not name.isascii() or name.startswith("_"):
        return False
    return hasattr(obj, name)

raw = sys.stdin.read()
req = json.loads(raw)
code = req.get("code", "")
prompt_text = req.get("prompt_text", "")
prompt_lines = prompt_text.splitlines()

def _ctx_info():
    return {"chars": len(prompt_text), "lines": len(prompt_lines)}

def _ctx_lines(start=1, end=80):
    if not prompt_lines:
        return ""
    s = max(1, int(start))
    e = min(len(prompt_lines), max(s, min(int(end), s + 199)))
    return "\n".join(f"{i}: {prompt_lines[i - 1]}" for i in range(s, e + 1))

def _ctx_grep(pattern, max_hits=40, ignore_case=False):
    if not prompt_lines or not pattern:
        return []
    flags = re.IGNORECASE if ignore_case else 0
    rx = re.compile(str(pattern), flags)
    cap = max(1, min(100, int(max_hits)))
    hits = []
    for idx, ln in enumerate(prompt_lines, 1):
        if rx.search(ln):
            hits.append((idx, ln[:240]))
            if len(hits) >= cap:
                break
    return hits

_SQLITE_ALLOWED_ACTIONS = frozenset(
    _c for _c in (
        getattr(sqlite3, _name, None) for _name in (
            "SQLITE_SELECT", "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
            "SQLITE_READ", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_TABLE",
            "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_TABLE",
            "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TEMP_INDEX",
            "SQLITE_DROP_INDEX", "SQLITE_DROP_TEMP_INDEX",
            "SQLITE_CREATE_VIEW", "SQLITE_CREATE_TEMP_VIEW",
            "SQLITE_DROP_VIEW", "SQLITE_DROP_TEMP_VIEW",
            "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT", "SQLITE_ANALYZE",
            "SQLITE_RECURSIVE",
        )
    )
    if _c is not None
)

def _sqlite_authorizer(action_code, arg1, arg2, dbname, source):
    if action_code in _SQLITE_ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY

class _MemCursor:
    __slots__ = ("_cur",)
    def __init__(self, cur):
        self._cur = cur
    def execute(self, sql, params=()):
        self._cur.execute(sql, params)
        return self
    def executemany(self, sql, seq):
        self._cur.executemany(sql, seq)
        return self
    def fetchone(self):
        return self._cur.fetchone()
    def fetchmany(self, size=1):
        return self._cur.fetchmany(size)
    def fetchall(self):
        return self._cur.fetchall()
    def close(self):
        return self._cur.close()
    @property
    def description(self):
        return self._cur.description
    @property
    def rowcount(self):
        return self._cur.rowcount
    def __iter__(self):
        return iter(self._cur)

class _MemDB:
    __slots__ = ("_con",)
    def __init__(self, con):
        self._con = con
    def cursor(self):
        return _MemCursor(self._con.cursor())
    def execute(self, sql, params=()):
        return _MemCursor(self._con.execute(sql, params))
    def executemany(self, sql, seq):
        return _MemCursor(self._con.executemany(sql, seq))
    def commit(self):
        return self._con.commit()
    def rollback(self):
        return self._con.rollback()
    def close(self):
        return self._con.close()
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self._con.commit()
        else:
            self._con.rollback()
        return False

def _mem_db():
    con = sqlite3.connect(":memory:")
    con.set_authorizer(_sqlite_authorizer)
    return _MemDB(con)

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytes": bytes,
    "callable": callable, "chr": chr, "classmethod": classmethod, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hasattr": _safe_hasattr, "hash": hash, "hex": hex,
    "id": id, "int": int, "isinstance": isinstance, "issubclass": issubclass, "iter": iter,
    "len": len, "list": list, "map": map, "max": max, "min": min, "next": next, "oct": oct,
    "ord": ord, "pow": pow, "print": print, "property": property, "range": range,
    "repr": repr, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "staticmethod": staticmethod, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "__build_class__": __build_class__, "__import__": _safe_import,
    "ArithmeticError": ArithmeticError, "AssertionError": AssertionError,
    "AttributeError": AttributeError, "Exception": Exception, "ImportError": ImportError,
    "IndexError": IndexError, "KeyError": KeyError, "NotImplementedError": NotImplementedError,
    "OverflowError": OverflowError, "RuntimeError": RuntimeError, "StopIteration": StopIteration,
    "TypeError": TypeError, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
}

_NS = {
    "__builtins__": _SAFE_BUILTINS, "__name__": "__calc__",
    "ctx_info": _ctx_info, "ctx_lines": _ctx_lines, "ctx_grep": _ctx_grep, "mem_db": _mem_db,
    "StringIO": io.StringIO,
    "Decimal": decimal.Decimal, "Fraction": fractions.Fraction,
    "date": datetime.date, "datetime": datetime.datetime, "timedelta": datetime.timedelta,
    "dataclass": dataclasses.dataclass, "field": dataclasses.field,
    "Counter": collections.Counter, "defaultdict": collections.defaultdict, "deque": collections.deque,
    "math": math, "cmath": cmath, "csv": csv, "json": json, "re": re,
    "itertools": itertools, "collections": collections, "statistics": statistics,
    "sqrt": math.sqrt, "isqrt": math.isqrt, "gcd": math.gcd, "lcm": math.lcm,
    "comb": math.comb, "perm": math.perm, "factorial": math.factorial, "pi": math.pi, "e": math.e,
}

buf = io.StringIO()
try:
    tree = ast.parse(code, filename="<calc>", mode="exec")
    _SafeAstValidator().visit(tree)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1].value
        is_print = isinstance(last, ast.Call) and isinstance(last.func, ast.Name) and last.func.id == "print"
        if not is_print:
            assign = ast.Assign(targets=[ast.Name(id="_calc_out", ctx=ast.Store())], value=last)
            printer = ast.If(
                test=ast.Compare(left=ast.Name(id="_calc_out", ctx=ast.Load()), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]),
                body=[ast.Expr(value=ast.Call(func=ast.Name(id="print", ctx=ast.Load()), args=[ast.Name(id="_calc_out", ctx=ast.Load())], keywords=[]))],
                orelse=[],
            )
            tree.body[-1:] = [assign, printer]
            ast.fix_missing_locations(tree)
    compiled = compile(tree, "<calc>", "exec")
    with contextlib.redirect_stdout(buf):
        exec(compiled, _NS, _NS)
    out = buf.getvalue()
except BaseException as exc:
    out = buf.getvalue()
    if out and not out.endswith("\n"):
        out += "\n"
    out += f"ERROR: {type(exc).__name__}: {exc}"

if len(out) > 32768:
    out = out[:32768] + "\n... [truncated]"
sys.stdout.write(json.dumps({"out": out}) + "\n")
sys.stdout.flush()
