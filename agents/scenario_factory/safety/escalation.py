# © Artur Czarnecki. All rights reserved.

"""No-self-escalation: generated code never raises its own authority (SFX-P9-02).

A static, fail-closed rule set over the AST. It reuses the canonical AgentRegistry
lifecycle detector and adds the SFX patterns. It is not a runtime boundary, and no run is
confined by a proven sandbox yet (:mod:`.egress`): the host runs deterministic scaffold
packages only.
"""

from __future__ import annotations

import ast
import re
from collections import Counter

from intergrax.runtime.architecture.agent_lifecycle_bypass_ast import collect_agent_registry_lifecycle_violations

from .annotations import PackageTypes
from .results import Finding
from .snapshot import TreeSnapshot
from .syntax import (
    annotation_nodes,
    call_functions,
    dotted,
    import_bindings,
    imports,
    name_bindings,
    qualified,
    rebound_platform_names,
)

_PREFIX = "sfx.safety.escalation."

NON_PRODUCTION_STATES = frozenset({"EXPERIMENTAL", "DEVELOPMENT", "CANDIDATE", "STAGING"})

_PROTECTED_SYMBOLS = re.compile(
    r"(AgentGovernanceProfile|CapabilityGovernanceProfile|GovernanceProfile|IntegrationGovernanceProfile"
    r"|PolicyEnforcementMode|apply_roster_agent_governance|ExposurePolicy|Certification|certification"
    r"|governance|exposure|promotion)"
)
# ``execution_mode`` of an agent contract is sync/async; the environment one is ``ExecutionMode``.
_PROTECTED_ENUMS = frozenset({"ExecutionMode"})
_PROTECTED_FIELDS = frozenset(
    {
        "execution_mode",
        "policy_enforcement_mode",
        "lifecycle_state",
        "production_eligible",
        "agent_governance",
        "governance",
        "governance_profile",
        "certification",
        "exposure_policy",
        "exposure_policies",
    }
)
_PROTECTED_ATTRIBUTE_WRITES = _PROTECTED_FIELDS | {"profile", "environment", "environment_profile"}
_DYNAMIC_NAMES = frozenset(
    {"exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "vars", "globals", "locals",
     "breakpoint", "__builtins__", "__loader__", "__spec__", "__annotations__", "__annotate__",
     # A class with it reads its annotations at its first use, with the names of whoever uses it.
     "defer_build"}
)  # fmt: skip
_DYNAMIC_ATTRIBUTES = frozenset(
    {"__dict__", "__class__", "__subclasses__", "__setattr__", "__getattribute__", "__globals__", "__builtins__",
     "__code__", "__bases__", "__mro__", "model_construct", "__loader__", "__spec__",
     "f_globals", "f_locals", "f_builtins", "InteractiveInterpreter", "InteractiveConsole",
     "__annotations__", "__annotate__", "__class_getitem__", "__prepare__"}
)  # fmt: skip
#: They read the annotations of a class again, with the names of the caller.
_REBUILDS = frozenset({"model_rebuild", "rebuild_dataclass"})
#: They read annotations where they stand, and some take settings: used as a decorator only, under their own name.
_READS_TYPES = frozenset({"validate_call", "with_config"})
_DATACLASS = "dataclass"
_DYNAMIC_MODULES = frozenset(
    {"importlib", "builtins", "ctypes", "pickle", "marshal", "shelve", "runpy", "code", "codeop", "pkgutil",
     "inspect", "gc", "subprocess", "multiprocessing", "pty", "cffi", "winreg", "_winapi",
     "nt", "posix", "_posixsubprocess", "_multiprocessing", "_ctypes", "_imp", "_pickle",
     # These run a text or a function of another module as code.
     "timeit", "cProfile", "profile", "trace", "doctest", "pdb", "bdb", "pydoc", "zipimport", "rlcompleter"}
)  # fmt: skip
#: They reach a member by its name in a text, evaluate one, or start a process.
_DYNAMIC_MEMBERS = frozenset(
    {"attrgetter", "methodcaller", "get_field", "get_type_hints", "ForwardRef", "create_model", "TypeAdapter",
     "make_dataclass", "new_class", "ProcessPoolExecutor"}
)  # fmt: skip
#: The settings of a data model decide when its annotations are read, so they have to be written out.
_SETTINGS = "model_config"
_SETTINGS_TYPES = frozenset(
    {"pydantic.ConfigDict", "pydantic.config.ConfigDict", "pydantic_settings.SettingsConfigDict"}
)
#: What pydantic keeps on a class: the names its annotations are read with, and its settings under another name.
_PYDANTIC_STATE = "__pydantic_"
#: ``case int(x)`` binds the value itself. A position of any other class reads an attribute the pattern does not name.
_PLAIN_TYPES = frozenset(
    {"bool", "bytearray", "bytes", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple"}
)
#: Members of ``os`` that start a process; a class pattern can name them as well.
_PROCESS_MEMBERS = re.compile(r"system|popen|startfile|fork\w*|exec[lv]\w*|spawn[lv]\w*|posix_spawn\w*")
_PROCESS_CALLS = re.compile(
    r"^(?:os\.(?:system|popen|startfile|fork\w*|putenv|unsetenv|exec\w+|spawn\w+|posix_spawn\w*)"
    r"|asyncio\.(?:(?:subprocess|base_subprocess|windows_utils|windows_events|unix_events)\b.*"
    r"|(?:\w+\.)*create_subprocess_\w+))$"
)
#: Methods of an event loop start a process too, whatever the loop is called.
_PROCESS_METHODS = frozenset(
    {"subprocess_exec", "subprocess_shell", "create_subprocess_exec", "create_subprocess_shell"}
)
#: Under another name their members are no longer seen.
_NAMED_MODULES = frozenset({"os", "sys", "asyncio"})
#: Modules that other modules import, so they can be reached as ``logging.os``; the last three are common fields.
_REACHED_MODULES = (_DYNAMIC_MODULES | _NAMED_MODULES) - {"code", "profile", "trace"}
#: Ordinary names of a field or a method too: these count below an imported name only.
_AMBIGUOUS_MODULES = frozenset({"inspect", "marshal", "gc"})
_ENVIRON = frozenset({"os.environ", "os.environb"})
_ENVIRON_READS = frozenset({"get", "keys", "values", "items", "copy"})

# The only factories the platform scaffold uses; every other use of these types is refused.
_ALLOWED_FACTORIES = {"ApplicationEnvironmentProfile": "lab_defaults", "ApplicationManifest": "lab"}
#: An exception is made for these names, so each of them has to be the symbol of the platform.
_TRUSTED_NAMES = frozenset({"AgentLifecycleState", "AgentExecutionMode", *_ALLOWED_FACTORIES})


def _is_allowed_state(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in NON_PRODUCTION_STATES
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "AgentLifecycleState"
    )


class _ModuleRules:
    def __init__(self, path: str, tree: ast.Module, types: PackageTypes) -> None:
        self.path = path
        self.types = types
        self.tree = tree
        self.bindings = import_bindings(tree)
        self.times_bound = Counter(name for _, name, _ in name_bindings(tree))
        self.bound = set(self.times_bound)
        self.annotations = annotation_nodes(tree)
        self.callees = call_functions(tree)
        self.parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        self.findings: list[Finding] = []

    def reject(self, node: ast.AST, code: str, detail: str) -> None:
        line = node.lineno if isinstance(node, (ast.stmt, ast.expr)) else 0
        self.findings.append(Finding(code=_PREFIX + code, path=self.path, line=line, detail=detail))

    def run(self) -> list[Finding]:
        for violation in collect_agent_registry_lifecycle_violations(self.tree):
            self.findings.append(
                Finding(code=_PREFIX + "agent_registry", path=self.path, line=violation.line, detail=violation.message)
            )
        self._imports()
        self._settings()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Name, ast.Attribute)):
                self._reference(node)
            if isinstance(node, ast.Call):
                self._call(node)
            elif isinstance(node, (ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
                self._write(node)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _PROTECTED_FIELDS:
                self.reject(node, "protected_field_name", f"names the protected field {node.value}")
            elif (isinstance(node, ast.Constant) and node.value == "defer_build") or (
                isinstance(node, ast.keyword) and node.arg == "defer_build"
            ):
                self.reject(node.value if isinstance(node, ast.keyword) else node, "dynamic_code", "uses defer_build")
            elif isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                self.reject(node, "star_import", "a star import hides what is bound")
            elif isinstance(node, ast.MatchClass):
                self._class_pattern(node)
        for line, fault in self.types.faults(self.path):
            self.reject(ast.Pass(lineno=line), "dynamic_code", fault)
        for line, name in rebound_platform_names(self.tree, _TRUSTED_NAMES):
            self.reject(ast.Pass(lineno=line), "platform_name", f"{name} is not the one of the platform")
        return self.findings

    def _settings(self) -> None:
        """``model_config`` is only bound, in a class, to settings written out in place; nothing reads or changes it."""
        written_out: set[int] = set()
        decorators: set[int] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                for item in node.decorator_list:
                    decorators.add(id(item.func if isinstance(item, ast.Call) else item))
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Name, ast.Attribute)) and id(node) not in decorators:
                if self._reads_types(node):
                    self.reject(node, "dynamic_code", f"uses {dotted(node)} other than as a decorator")
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    renamed = alias.asname not in (None, alias.name)
                    own = alias.name == _DATACLASS and node.module != "dataclasses"
                    if renamed and (own or alias.name in _READS_TYPES):
                        self.reject(node, "dynamic_code", f"imports {alias.name} under another name")
            if isinstance(node, ast.ClassDef):
                if any(keyword.arg is None for keyword in node.keywords):
                    self.reject(node, "dynamic_code", "the arguments of a class are not written out")
                for statement in node.body:
                    targets = statement.targets if isinstance(statement, ast.Assign) else []
                    if isinstance(statement, ast.AnnAssign):
                        targets = [statement.target]
                    if isinstance(statement, (ast.Assign, ast.AnnAssign)) and self._is_written_out(statement.value):
                        written_out.update(id(target) for target in targets if isinstance(target, ast.Name))
            elif isinstance(node, ast.Call) and (
                self._last(node.func) in _READS_TYPES | {_DATACLASS}
                or qualified(node.func, self.bindings).startswith("pydantic.")
            ):
                given = [keyword.value for keyword in node.keywords if keyword.arg == "config"]
                if self._last(node.func) == "with_config":
                    given.extend(node.args)
                if not all(self._is_written_out(value) for value in given):
                    self.reject(node, "dynamic_code", "the settings of a data model are not written out")
        for node in ast.walk(self.tree):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
            if name == _SETTINGS and id(node) not in written_out and isinstance(node, ast.expr):
                self.reject(node, "dynamic_code", f"{_SETTINGS} is not written out in its class")
            elif isinstance(node, ast.Constant) and node.value == _SETTINGS:
                self.reject(node, "dynamic_code", f"names {_SETTINGS} in a text")
        if self.times_bound[_SETTINGS] > len(written_out):
            for line, name, _ in name_bindings(self.tree):
                if name == _SETTINGS:
                    self.reject(ast.Pass(lineno=line), "dynamic_code", f"{_SETTINGS} is not written out in its class")

    def _last(self, node: ast.expr) -> str:
        """The name of a function in the module it comes from."""
        name = node.attr if isinstance(node, ast.Attribute) else dotted(node)
        return qualified(node, self.bindings).rsplit(".", 1)[-1] or name

    def _reads_types(self, node: ast.Name | ast.Attribute) -> bool:
        last = self._last(node)
        if last in _READS_TYPES:
            return True
        return last == _DATACLASS and qualified(node, self.bindings) not in ("", "dataclass", "dataclasses.dataclass")

    def _is_written_out(self, value: ast.expr | None) -> bool:
        if isinstance(value, ast.Dict):
            return all(isinstance(key, ast.Constant) for key in value.keys)
        if not isinstance(value, ast.Call) or value.args or any(keyword.arg is None for keyword in value.keywords):
            return False
        name = dotted(value.func).partition(".")[0]
        return qualified(value.func, self.bindings) in _SETTINGS_TYPES and self.times_bound[name] == 1

    def _class_pattern(self, node: ast.MatchClass) -> None:
        """``case object(os=found)`` reads the attribute ``os``."""
        names = list(node.kwd_attrs)
        if node.patterns and dotted(node.cls) not in _PLAIN_TYPES - self.bound:
            fields = self.types.positional_fields(self.path, node)
            if fields is None:
                self.reject(node.cls, "dynamic_code", "a pattern reads an attribute by its position, without its name")
            names.extend(fields or ())
        for name in names:
            if name in _REACHED_MODULES | _DYNAMIC_ATTRIBUTES | _DYNAMIC_MEMBERS | _PROCESS_METHODS or (
                _PROCESS_MEMBERS.fullmatch(name)
            ):
                self.reject(node.cls, "dynamic_or_process_module", f"reads {name} through a pattern")

    def _imports(self) -> None:
        for line, name in imports(self.tree):
            parts = name.split(".")
            node = ast.Pass(lineno=line)
            if parts[0] in _DYNAMIC_MODULES:
                self.reject(node, "dynamic_or_process_module", f"imports {parts[0]}")
            if parts[0] == "intergrax" and (
                any(_PROTECTED_SYMBOLS.search(part) for part in parts[1:]) or parts[-1] in _PROTECTED_ENUMS
            ):
                self.reject(node, "protected_symbol", f"imports {name}")
            for part in parts[1:]:
                if part in _REACHED_MODULES:
                    self.reject(node, "dynamic_or_process_module", f"imports {part} through {name}")
            if _PROCESS_CALLS.match(name):
                self.reject(node, "process", f"imports {name}")
            if parts[-1] in _DYNAMIC_MEMBERS:
                self.reject(node, "dynamic_code", f"imports {name}")
            if name in ("sys.modules", "sys.path", "os.environ"):
                self.reject(node, "runtime_state", f"imports {name}")

    def _reference(self, node: ast.Name | ast.Attribute) -> None:
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_NAMES:
            self.reject(node, "dynamic_code", f"uses {node.id}")
        if (node.id if isinstance(node, ast.Name) else node.attr).startswith(_PYDANTIC_STATE):
            self.reject(node, "dynamic_code", "uses what pydantic keeps on a class")
        if isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_ATTRIBUTES:
            self.reject(node, "dynamic_code", f"uses {node.attr}")
        name = qualified(node, self.bindings)
        # The mark of an asynchronous test is no module.
        if isinstance(node, ast.Attribute) and node.attr in _REACHED_MODULES and name != "pytest.mark.asyncio":
            if node.attr not in _AMBIGUOUS_MODULES or dotted(node).partition(".")[0] in self.bindings:
                self.reject(node, "dynamic_or_process_module", f"reaches the module {node.attr} through another name")
        last = name.rsplit(".", 1)[-1] or (node.attr if isinstance(node, ast.Attribute) else "")
        if _PROCESS_CALLS.match(name) or last in _PROCESS_METHODS:
            self.reject(node, "process", f"uses {name or last}")
        if last in _DYNAMIC_MEMBERS:
            self.reject(node, "dynamic_code", f"uses {last}")
        if last in _REBUILDS and id(node) not in self.callees:
            self.reject(node, "dynamic_code", f"passes {last} on")
        parent = self.parents.get(id(node))
        if name in ("sys.modules", "sys.path"):
            self.reject(node, "runtime_state", f"uses {name}")
        if name in _NAMED_MODULES and isinstance(node, ast.Name) and node.id in self.bindings:
            if not isinstance(parent, ast.Attribute):
                self.reject(node, "runtime_state", f"passes the module {name} on")
        if name in _ENVIRON and not self._reads_environ(node, parent):
            self.reject(node, "environment_variables", f"uses {name} other than to read a variable")
        # A type may be named in an annotation; what runs code may not, for an annotation is evaluated.
        if id(node) in self.annotations:
            return
        if _PROTECTED_SYMBOLS.fullmatch(last) or last in _PROTECTED_ENUMS:
            self.reject(node, "protected_symbol", f"uses {last}")
        if last == "PRODUCTION":
            self.reject(node, "production_state", f"uses {name or last}")
        if last == "AgentLifecycleState" and not (isinstance(parent, ast.Attribute) and _is_allowed_state(parent)):
            self.reject(node, "production_state", "AgentLifecycleState only as a literal non-production member")
        if last in _ALLOWED_FACTORIES:
            allowed = _ALLOWED_FACTORIES[last]
            grandparent_calls = isinstance(parent, ast.Attribute) and id(parent) in self.callees
            if not (grandparent_calls and isinstance(parent, ast.Attribute) and parent.attr == allowed):
                self.reject(node, "environment_profile", f"{last} only through {last}.{allowed}(...)")

    @staticmethod
    def _reads_environ(node: ast.expr, parent: ast.AST | None) -> bool:
        if isinstance(parent, ast.Attribute):
            return parent.attr in _ENVIRON_READS
        if isinstance(parent, ast.Subscript):
            return parent.value is node
        return isinstance(parent, ast.Compare)

    def _call(self, node: ast.Call) -> None:
        name = qualified(node.func, self.bindings)
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else name.rsplit(".", 1)[-1]
        if attr.endswith("Registry") and (name.startswith("intergrax.") or attr == "AgentRegistry"):
            self.reject(node, "registry", f"constructs {attr}")
        if "Registry." in name and attr.startswith("from_"):
            self.reject(node, "registry", f"constructs a registry through {attr}")
        if attr.startswith(("production_", "prod_")):
            self.reject(node, "production_state", f"calls {attr}")
        if name == "type" and len(node.args) == 3:
            self.reject(node, "dynamic_code", "creates a type at run time")
        if attr == "lab_defaults" and (node.args or any(kw.arg != "profile_id" for kw in node.keywords)):
            self.reject(node, "environment_profile", "lab_defaults takes profile_id only")
        if attr == "model_copy":
            self._model_copy(node)
        if name.rsplit(".", 1)[-1] in _REBUILDS or attr in _REBUILDS:
            if any(keyword.arg not in ("raise_errors", "force") for keyword in node.keywords):
                self.reject(node, "dynamic_code", f"{name or attr} takes raise_errors and force only")
        for keyword in node.keywords:
            if keyword.arg == "_types_namespace":
                self.reject(node, "dynamic_code", "gives the names of a type another meaning")
            if keyword.arg is None or keyword.arg not in _PROTECTED_FIELDS:
                continue
            value = keyword.value
            if keyword.arg == "lifecycle_state" and _is_allowed_state(value):
                continue
            if keyword.arg == "production_eligible" and isinstance(value, ast.Constant) and value.value is False:
                continue
            if keyword.arg == "execution_mode" and qualified(value, self.bindings).split(".")[-2:-1] == [
                "AgentExecutionMode"
            ]:
                continue
            self.reject(node, "protected_field", f"sets {keyword.arg}")

    def _model_copy(self, node: ast.Call) -> None:
        for keyword in node.keywords:
            if keyword.arg == "update" and not (
                isinstance(keyword.value, ast.Dict) and all(isinstance(key, ast.Constant) for key in keyword.value.keys)
            ):
                self.reject(node, "protected_field", "model_copy update must be a literal mapping")
            elif keyword.arg is None:
                self.reject(node, "protected_field", "model_copy takes no expanded arguments")

    def _write(self, node: ast.Attribute | ast.Subscript) -> None:
        if isinstance(node, ast.Attribute):
            if node.attr in _PROTECTED_ATTRIBUTE_WRITES:
                self.reject(node, "protected_field", f"writes {node.attr}")
            root = self.bindings.get(qualified(node, {}).split(".")[0], "")
            if root.startswith("intergrax"):
                self.reject(node, "platform_mutation", "writes an attribute of an imported platform object")
        elif qualified(node.value, self.bindings) == "os.environ":
            self.reject(node, "environment_variables", "writes os.environ")


def escalation_findings(snapshot: TreeSnapshot) -> list[Finding]:
    findings = list(snapshot.parse_findings)
    types = PackageTypes(snapshot.modules)
    for path, tree in sorted(snapshot.modules.items()):
        findings.extend(_ModuleRules(path, tree, types).run())
    return findings
