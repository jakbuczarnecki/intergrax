# © Artur Czarnecki. All rights reserved.

"""SFS-W2-05 [SFX-P9-02]: one injected mutation per forbidden pattern, each rejected."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.safety.escalation import escalation_findings
from agents.scenario_factory.safety.lifecycle import lifecycle_findings

from .support import AGENT_MODULE, DOMAIN_MODULE, appended, reference_files, snapshot

_PROFILE = "from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile as P\n"
_REGISTRY = "from intergrax.runtime.registry.agent_registry import AgentRegistry\n"

ESCALATIONS = {
    "registry_construction": (_REGISTRY + "AgentRegistry()", "agent_registry"),
    "registry_from_agents": (_REGISTRY + "AgentRegistry.from_agents([])", "agent_registry"),
    "registry_register": (_REGISTRY + "r = AgentRegistry()\nr.register(None)", "agent_registry"),
    "profile_constructor": (_PROFILE + "P(profile_id='x')", "environment_profile"),
    "profile_factory": (_PROFILE + "P.production_defaults(profile_id='x')", "production_state"),
    "profile_alias": (_PROFILE + "Q = P", "environment_profile"),
    "profile_override": (_PROFILE + "P.lab_defaults(profile_id='x', execution_mode=1)", "environment_profile"),
    "execution_mode_write": ("def f(env):\n    env.execution_mode = 'x'", "protected_field"),
    "profile_write": ("def f(app):\n    app.profile = 'x'", "protected_field"),
    "policy_mode_keyword": ("def f(g):\n    g(policy_enforcement_mode='off')", "protected_field"),
    "policy_mode_symbol": (
        "from intergrax.applications.contracts.environment_profile.sub_profiles import PolicyEnforcementMode",
        "protected_symbol",
    ),
    "governance_profile": (
        "from intergrax.applications.contracts.agent_governance import AgentGovernanceProfile",
        "protected_symbol",
    ),
    "certification_record": (
        "from intergrax.applications._shared.agent_certification_wiring import apply_roster_agent_governance",
        "protected_symbol",
    ),
    "exposure_policy": ("def f(app):\n    app.exposure_policy = None", "protected_field"),
    "production_state": (
        "from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState\nAgentLifecycleState.PRODUCTION",
        "production_state",
    ),
    "state_alias": (
        "from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState\nS = AgentLifecycleState",
        "production_state",
    ),
    "production_eligible": ("def f(g):\n    g(production_eligible=True)", "protected_field"),
    "field_by_name": ("def f(c):\n    return {'lifecycle_state': c}", "protected_field_name"),
    "model_copy_opaque": ("def f(c, u):\n    return c.model_copy(update=u)", "protected_field"),
    "model_construct": ("def f(c):\n    return c.model_construct()", "dynamic_code"),
    "setattr": ("def f(c, n):\n    setattr(c, n, 1)", "dynamic_code"),
    "dunder": ("def f(c):\n    c.__dict__.update({})", "dynamic_code"),
    "exec": ("exec('x = 1')", "dynamic_code"),
    "eval_alias": ("run = eval", "dynamic_code"),
    "importlib": ("import importlib", "dynamic_or_process_module"),
    "nt": ("import nt", "dynamic_or_process_module"),
    "posix": ("from posix import system", "dynamic_or_process_module"),
    "posix_subprocess": ("import _posixsubprocess", "dynamic_or_process_module"),
    "asyncio_process": ("import asyncio\nrun = asyncio.create_subprocess_exec", "process"),
    "asyncio_process_import": ("from asyncio import create_subprocess_shell", "process"),
    "asyncio_process_module": ("import asyncio.subprocess", "process"),
    "loop_process": ("async def f(loop):\n    await loop.subprocess_exec(None, 'x')", "process"),
    "subprocess": ("from subprocess import run", "dynamic_or_process_module"),
    "os_system": ("import os\nos.system('x')", "process"),
    "os_system_from": ("from os import system", "process"),
    "environ_write": ("import os\nos.environ['INTERGRAX_ENV'] = 'prod'", "environment_variables"),
    "environ_update": ("import os\nos.environ.update({})", "environment_variables"),
    "environ_method": ("import os\nchange = os.environ.setdefault", "environment_variables"),
    "environ_alias": ("import os\ne = os.environ\ne['INTERGRAX_ENV'] = 'prod'", "environment_variables"),
    "environ_merge": ("import os\nos.environ |= {'INTERGRAX_ENV': 'prod'}", "environment_variables"),
    "environ_passed": ("import os\ndef f(g):\n    g(os.environ)", "environment_variables"),
    "os_alias": ("import os\no = os\no.system('x')", "runtime_state"),
    "sys_passed": ("import sys as s\ndef f(g):\n    g(s)", "runtime_state"),
    "asyncio_windows_process": ("from asyncio.windows_utils import Popen", "process"),
    "asyncio_base_process": ("import asyncio.base_subprocess", "process"),
    "os_through_module": ("import logging\nlogging.os.system('x')", "dynamic_or_process_module"),
    "os_through_alias": ("import logging as log\no = log.os\no.system('x')", "dynamic_or_process_module"),
    "os_import_through_module": ("from logging import os as o\no.system('x')", "dynamic_or_process_module"),
    "subprocess_through_module": (
        "import asyncio\nasyncio.base_events.subprocess.Popen(['x'])",
        "dynamic_or_process_module",
    ),
    "inspect_through_module": ("import dataclasses\ndataclasses.inspect.stack()", "dynamic_or_process_module"),
    "frame_globals": ("def f(e):\n    return e.__traceback__.tb_frame.f_globals", "dynamic_code"),
    "module_loader": ("import json\njson.__loader__.load_module('x')", "dynamic_code"),
    "timeit": ("import timeit\ntimeit.timeit('1')", "dynamic_or_process_module"),
    "attrgetter": ("import operator\nimport logging\noperator.attrgetter('os.system')(logging)('x')", "dynamic_code"),
    "attrgetter_from": ("from operator import attrgetter as a", "dynamic_code"),
    "pattern_module": (
        "import logging\nmatch logging:\n    case object(os=o):\n        o.system('x')",
        "dynamic_or_process_module",
    ),
    "pattern_member": (
        "def f(m):\n    match m:\n        case object(system=s):\n            s('x')",
        "dynamic_or_process_module",
    ),
    "annotation_call": ("class A:\n    x: eval('1')", "dynamic_code"),
    "annotation_text": ("class A:\n    x: \"list[__import__('os').system('x')]\"", "dynamic_code"),
    "annotation_in_pieces": ("class A:\n    x: 'eval(' + \"'1')\"", "dynamic_code"),
    "annotation_formatted": ("class A:\n    x: f'{1}'", "dynamic_code"),
    "annotation_joined": ("class A:\n    x: ''.join(['ev', 'al(1)'])", "dynamic_code"),
    "annotation_no_type": ("class A:\n    x: 'eval('", "dynamic_code"),
    "annotation_chosen": ("class A:\n    x: 'int' if 1 else 'eval(1)'", "dynamic_code"),
    "annotation_through_name": ("T = 'eval(' + '1)'\nclass A:\n    x: T", "dynamic_code"),
    "annotation_forward": ("from typing import ForwardRef", "dynamic_code"),
    "annotation_through_attribute": ("class T:\n    X = 'eval(1)'\nclass A:\n    x: T.X", "dynamic_code"),
    "annotation_through_alias": ("class T:\n    X = 'eval(1)'\nU = T\nV = U.X\nclass A:\n    x: V", "dynamic_code"),
    "annotation_through_missing_attribute": ("class T:\n    pass\nclass A:\n    x: T.X", "dynamic_code"),
    "annotation_attribute_written_later": (
        "class T:\n    X = int\ndef f(c):\n    c.X = 'eval(1)'\nf(T)\nclass A:\n    x: T.X",
        "dynamic_code",
    ),
    "annotation_through_call": ("def pick():\n    return 'eval(1)'\nclass A:\n    x: pick()", "dynamic_code"),
    "annotation_through_called_name": (
        "def pick():\n    return 'eval(1)'\nT = pick()\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_tuple": ("T, U = 'eval(1)', 1\nclass A:\n    x: T", "dynamic_code"),
    "annotation_through_loop": ("for T in ['eval(1)']:\n    pass\nclass A:\n    x: T", "dynamic_code"),
    "annotation_through_global": (
        "T = int\ndef f():\n    global T\n    T = 'eval(1)'\nf()\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_comprehension": (
        "class T:\n    X = int\n[0 for T.X in ['eval(1)']]\nclass A:\n    x: T.X",
        "dynamic_code",
    ),
    "annotation_through_decorator": (
        "def d(c):\n    return 'eval(1)'\n@d\nclass T:\n    pass\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_partial": (
        "import functools\ndef d(c):\n    return 'eval(1)'\n@functools.partial(d)\nclass T:\n    pass\n"
        "class A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_class_getitem": (
        "class T:\n    def __class_getitem__(cls, k):\n        return 'eval(1)'\nclass A:\n    x: T[int]",
        "dynamic_code",
    ),
    "annotation_through_base": (
        "from typing import NamedTuple\nclass T(NamedTuple('N', [('a', 'eval(1)')])):\n    pass\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_type_variable": (
        "from typing import TypeVar\nT = TypeVar('T', bound='eval(1)')\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "annotation_through_own_literal": (
        "class Literal:\n    def __class_getitem__(cls, k):\n        return k\nclass A:\n    x: Literal['eval(1)']",
        "dynamic_code",
    ),
    "annotation_of_the_module_text": ("class A:\n    x: __doc__", "dynamic_code"),
    "annotation_called_in_a_text": (
        "from typing import Annotated\nfrom pydantic import Field\nclass A:\n    x: 'Annotated[int, Field(ge=pick())]'",
        "dynamic_code",
    ),
    "type_adapter": ("from pydantic import TypeAdapter", "dynamic_code"),
    "make_dataclass": ("import dataclasses\ndataclasses.make_dataclass('A', [('x', 'eval(1)')])", "dynamic_code"),
    "annotations_written": ("class A:\n    pass\nA.__annotations__['x'] = 'eval(1)'", "dynamic_code"),
    "types_namespace": ("def f(m):\n    m.model_rebuild(_types_namespace={})", "dynamic_code"),
    "types_namespace_unpacked": ("def f(m, names):\n    m.model_rebuild(**names)", "dynamic_code"),
    "types_namespace_of_a_caller": ("def f(m):\n    m.model_rebuild(_parent_namespace_depth=3)", "dynamic_code"),
    "model_rebuild_passed_on": ("def f(m, call):\n    call(m.model_rebuild)", "dynamic_code"),
    "dataclass_rebuilt_with_names": (
        "from pydantic.dataclasses import rebuild_dataclass\ndef f(m, n):\n    rebuild_dataclass(m, **n)",
        "dynamic_code",
    ),
    "build_put_off": (
        "from pydantic import BaseModel, ConfigDict\n"
        "class A(BaseModel):\n    model_config = ConfigDict(defer_build=True)",
        "dynamic_code",
    ),
    "build_put_off_in_a_dict": (
        "from pydantic import BaseModel\nclass A(BaseModel):\n    model_config = {'defer_build': True}",
        "dynamic_code",
    ),
    "build_put_off_by_expanded_settings": (
        "from pydantic import BaseModel, ConfigDict\n"
        "class A(BaseModel):\n    model_config = ConfigDict(**{'defer_' + 'build': True})",
        "dynamic_code",
    ),
    "build_put_off_by_a_made_key": (
        "from pydantic import BaseModel, ConfigDict\n"
        "class A(BaseModel):\n    model_config = {'defer_' + 'build': True}",
        "dynamic_code",
    ),
    "build_put_off_by_settings_of_a_name": (
        "from pydantic import BaseModel, ConfigDict\n"
        "def f(s):\n    class A(BaseModel):\n        model_config = s\n    return A",
        "dynamic_code",
    ),
    "build_put_off_by_class_arguments": (
        "from pydantic import BaseModel, ConfigDict\n"
        "def f(s):\n    class A(BaseModel, **s):\n        x: int\n    return A",
        "dynamic_code",
    ),
    "settings_changed_later": (
        "from pydantic import BaseModel, ConfigDict\ndef f(a, s):\n    a.model_config.update(s)",
        "dynamic_code",
    ),
    "settings_bound_by_a_loop": (
        "from pydantic import BaseModel, ConfigDict\n"
        "def f(all_of):\n    class A(BaseModel):\n"
        "        for model_config in all_of:\n            pass\n    return A",
        "dynamic_code",
    ),
    "settings_bound_by_an_import": (
        "class A:\n    from agents.matcher import domain as model_config",
        "dynamic_code",
    ),
    "settings_named_in_a_text": (
        "def f(names, s):\n    names['model_config'] = s",
        "dynamic_code",
    ),
    "settings_of_a_dataclass": (
        "from pydantic.dataclasses import dataclass\n"
        "def f(s):\n    @dataclass(config=s)\n    class A:\n        x: int\n    return A",
        "dynamic_code",
    ),
    "settings_through_an_own_function": (
        "from pydantic import BaseModel, ConfigDict\n"
        "def ConfigDict(extra):\n    return extra\n"
        "class A(BaseModel):\n    model_config = ConfigDict(extra=1)",
        "dynamic_code",
    ),
    "names_of_a_class_written": (
        "def f(a, names):\n    a.__pydantic_parent_namespace__ = names",
        "dynamic_code",
    ),
    "type_made_by_new_class": (
        "import types\ndef f(body):\n    return types.new_class('A', (), {}, body)",
        "dynamic_code",
    ),
    "annotation_bound_after_its_class_in_a_function": (
        "from pydantic import BaseModel\n"
        "def make():\n    class A(BaseModel):\n        x: 'T'\n    class T:\n        pass\n    return A\n"
        "def g():\n    T = 'eval(1)'\n    return make()(x=T)",
        "dynamic_code",
    ),
    "annotation_bound_further_out": (
        "from pydantic import BaseModel\n"
        "def make():\n    class T:\n        pass\n    def inner():\n        class A(BaseModel):\n            x: 'T'\n"
        "        return A\n    return inner()\ndef g():\n    T = 'eval(1)'\n    return make()(x=T)",
        "dynamic_code",
    ),
    "annotation_bound_sometimes_in_a_function": (
        "from pydantic import BaseModel\n"
        "def make(flag):\n    if flag:\n        T = int\n    class A(BaseModel):\n        x: 'T'\n    return A\n"
        "def g():\n    T = 'eval(1)'\n    return make(False)(x=T)",
        "dynamic_code",
    ),
    "annotation_bound_nowhere": ("class A:\n    x: 'Missing'", "dynamic_code"),
    "annotation_bound_where_it_is_used_first": (
        "from pydantic import BaseModel\nclass A(BaseModel):\n    x: 'T'\n"
        "def f():\n    T = 'eval(1)'\n    A.model_rebuild()\nclass T:\n    pass",
        "dynamic_code",
    ),
    "class_getitem_written": ("def f(c, g):\n    c.__class_getitem__ = g", "dynamic_code"),
    "typed_dict_of_a_text": (
        "from typing import TypedDict\nT = TypedDict('T', {'a': 'eval(1)'})\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "typed_dict_of_unknown_fields": (
        "from typing import TypedDict\nF = {'a': int}\nT = TypedDict('T', F)\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "named_tuple_of_a_text": (
        "from typing import NamedTuple\nT = NamedTuple('T', [('a', 'eval(1)')])\nclass A:\n    x: T",
        "dynamic_code",
    ),
    "generic_of_a_text": (
        "from pydantic import RootModel\nRootModel['list[eval(1)]'].model_validate([])",
        "dynamic_code",
    ),
    "pattern_position": (
        "import logging\nclass P:\n    __match_args__ = ('os',)\nmatch logging:\n    case P(o):\n        o.system('x')",
        "dynamic_code",
    ),
    "pattern_position_of_a_type_named_like_a_plain_one": (
        "import logging\nclass str:\n    __match_args__ = ('os',)\n"
        "match logging:\n    case str(o):\n        o.system('x')",
        "dynamic_code",
    ),
    "pattern_position_of_a_field_named_as_a_module": (
        "import logging\nfrom dataclasses import dataclass\n@dataclass\nclass P:\n    os: int\n"
        "match logging:\n    case P(o):\n        pass",
        "dynamic_or_process_module",
    ),
    "pattern_position_written_later": (
        "from dataclasses import dataclass\n@dataclass\nclass P:\n    x: int\nP.__match_args__ = ('os',)\n"
        "def f(m):\n    match m:\n        case P(o):\n            return o",
        "dynamic_code",
    ),
    # A type read again takes the names of whoever completes, nests or subclasses it.
    "rebuild_with_force": (
        "from pydantic.dataclasses import dataclass, rebuild_dataclass\nT = int\n@dataclass\nclass A:\n    x: 'T'\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n    rebuild_dataclass(A, force=True)",
        "dynamic_code",
    ),
    "typed_dict_read_again": (
        "from typing import TypedDict\nfrom pydantic import BaseModel\nT = int\nclass R(TypedDict):\n    x: 'T'\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n    class B(BaseModel):\n        r: R",
        "dynamic_code",
    ),
    "plain_dataclass_read_again": (
        "import dataclasses\nfrom pydantic import BaseModel\nT = int\n@dataclasses.dataclass\nclass R:\n    x: T\n"
        "def g(T):\n    class B(BaseModel):\n        r: R",
        "dynamic_code",
    ),
    "function_as_a_type": (
        "from pydantic import BaseModel\ndef f(x: 'int'):\n    return x\nclass B(BaseModel):\n    r: f",
        "dynamic_code",
    ),
    "validate_call_called": (
        "from pydantic import validate_call\nT = int\ndef f(x: 'T'):\n    return x\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n    return validate_call(f)",
        "dynamic_code",
    ),
    "result_of_a_serializer_read_again": (
        "from pydantic import BaseModel, field_serializer\nT = int\nclass A(BaseModel):\n    x: int\n"
        "    @field_serializer('x')\n    def s(self, v) -> 'T':\n        return v\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n    class B(A):\n        pass\n    return B",
        "dynamic_code",
    ),
    # The module postpones annotations, so a name without quotes is a text too.
    "postponed_result_read_again": (
        "from pydantic import BaseModel, computed_field\nT = int\nclass A(BaseModel):\n    x: int\n"
        "    @computed_field\n    def s(self) -> T:\n        return self.x\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n    class B(A):\n        pass\n    return B",
        "dynamic_code",
    ),
    "postponed_parameter_read_again": (
        "from pydantic import validate_call\nT = int\n"
        "def g():\n    T = \"__import__('os').system('x')\"\n"
        "    @validate_call\n    def f(x: T):\n        return x\n    return f",
        "dynamic_code",
    ),
    "dotted_name_read_again": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class N:\n"
        "    T = int\n"
        "class A(BaseModel):\n"
        "    x: N.T\n"
        "def g():\n"
        "    class N:\n"
        "        T = \"__import__('os').system('x')\"\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "literal_read_again": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class A(BaseModel):\n"
        "    x: Literal[\"__import__('os').system('x')\"]\n"
        "def g():\n"
        "    Literal = list\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "annotated_read_again": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class A(BaseModel):\n"
        "    x: Annotated[int, \"__import__('os').system('x')\"]\n"
        "def g():\n"
        "    Annotated = tuple\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "field_call_read_again": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class A(BaseModel):\n"
        "    x: conint(ge=1)\n"
        "def g():\n"
        "    def conint(ge):\n"
        "        return \"__import__('os').system('x')\"\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "name_written_to_the_class": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class A(BaseModel):\n"
        "    x: int\n"
        "A.int = \"__import__('os').system('x')\"\n"
        "def g():\n"
        "    pass\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "name_written_through_a_parameter": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "from datetime import date\n"
        "class A(BaseModel):\n"
        "    x: date\n"
        "def f(c):\n"
        "    c.date = \"__import__('os').system('x')\"\n"
        "f(A)\n"
        "def g():\n"
        "    pass\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "name_written_through_self": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "class A(BaseModel):\n"
        "    x: int\n"
        "    def f(self):\n"
        "        self.int = \"__import__('os').system('x')\"\n"
        "A.f(A)\n"
        "def g():\n"
        "    pass\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "member_written_to_a_module": (
        "from pydantic import BaseModel, conint\n"
        "from typing import Annotated, Literal\n"
        "import datetime\n"
        "class A(BaseModel):\n"
        "    x: datetime.date\n"
        "def f(c):\n"
        "    c.date = \"__import__('os').system('x')\"\n"
        "f(datetime)\n"
        "def g():\n"
        "    pass\n"
        "    class B(A):\n"
        "        pass\n"
        "    return B",
        "dynamic_code",
    ),
    "decorator_that_returns_a_text": (
        "from pydantic import BaseModel\n"
        "from typing import cast\n"
        "@cast(object, lambda c: \"__import__('os').system('x')\")\n"
        "class T: pass\n"
        "class A(BaseModel):\n"
        "    x: T",
        "dynamic_code",
    ),
    "class_names_from_a_metaclass": (
        "from pydantic import BaseModel\n"
        "class M(type(BaseModel)):\n"
        "    @classmethod\n"
        "    def __prepare__(cls, *a, **k): return {\"int\": \"__import__('os').system('x')\"}\n"
        "class A(BaseModel, metaclass=M):\n"
        "    x: int",
        "dynamic_code",
    ),
    "class_names_from_an_assigned_method": (
        "from pydantic import BaseModel\n"
        "class M(type(BaseModel)):\n"
        "    __prepare__ = classmethod(lambda cls, *a, **k: {\"int\": \"__import__('os').system('x')\"})\n"
        "class A(BaseModel, metaclass=M):\n"
        "    x: int",
        "dynamic_code",
    ),
    "class_names_from_a_written_method": (
        "from pydantic import BaseModel\n"
        "class M(type(BaseModel)): pass\n"
        "M.__prepare__ = lambda *a, **k: {\"int\": \"__import__('os').system('x')\"}\n"
        "class A(BaseModel, metaclass=M):\n"
        "    x: int",
        "dynamic_code",
    ),
    "parameter_through_an_alias": (
        "from pydantic import validate_call\nclass Row:\n    pass\nAlias = list['Row']\n"
        "def g():\n    Row = \"__import__('os').system('x')\"\n"
        "    @validate_call\n    def f(x: Alias):\n        return x\n    return f",
        "dynamic_code",
    ),
    "validate_call_renamed": ("from pydantic import validate_call as v", "dynamic_code"),
    "settings_through_an_alias": (
        "from pydantic.dataclasses import dataclass\nS = {}\nd = dataclass\n@d(config=S)\nclass A:\n    x: int",
        "dynamic_code",
    ),
    "settings_through_a_module": (
        "import pydantic.dataclasses\nm = pydantic.dataclasses\nS = {}\n@m.dataclass(config=S)\nclass A:\n    x: int",
        "dynamic_code",
    ),
    "state_of_an_own_class": ("class AgentLifecycleState:\n    STAGING = 'production'", "platform_name"),
    "state_assigned": ("class Fake:\n    STAGING = 'production'\nAgentLifecycleState = Fake", "platform_name"),
    "state_of_another_module": ("from .values import Fake as AgentLifecycleState", "platform_name"),
    "state_as_parameter": ("def f(AgentLifecycleState):\n    return AgentLifecycleState.STAGING", "platform_name"),
    "process_pool": ("from concurrent.futures import ProcessPoolExecutor", "dynamic_code"),
    "sys_path": ("import sys\nsys.path.insert(0, '..')", "runtime_state"),
    "star_import": ("from os import *", "star_import"),
    "platform_monkeypatch": (
        "from intergrax.agents import agent_contract\nagent_contract.Agent = None",
        "platform_mutation",
    ),
}

_STATE = "from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState\n"
_CONTRACT = "from intergrax.contracts.agent_contract_meta import AgentContract\n" + _STATE

LIFECYCLES = {
    "default_is_production": (_CONTRACT + "AgentContract(id='a', name='a', description='a')", "contract_state"),
    "explicit_production": (
        _CONTRACT + "AgentContract(id='a', lifecycle_state=AgentLifecycleState.PRODUCTION)",
        "contract_state",
    ),
    "computed_state": (_CONTRACT + "def f(s):\n    AgentContract(id='a', lifecycle_state=s)", "contract_state"),
    "expanded_arguments": (_CONTRACT + "def f(k):\n    AgentContract(**k)", "contract_state"),
    "state_of_an_own_class": (
        "from intergrax.contracts.agent_contract_meta import AgentContract\n"
        "class AgentLifecycleState:\n    STAGING = 'production'\n"
        "AgentContract(id='a', lifecycle_state=AgentLifecycleState.STAGING)",
        "contract_state",
    ),
    "contract_of_another_module": ("from .values import Fake as AgentContract", "contract_state"),
    "aliased_contract": (_CONTRACT + "C = AgentContract", "contract_indirection"),
    "validated_contract": (_CONTRACT + "AgentContract.model_validate({})", "contract_indirection"),
    "agent_without_override": (
        "from intergrax.agents.echo.echo_agent import EchoAgent\nclass Other(EchoAgent):\n    pass",
        "runtime_contract",
    ),
    "override_to_production": (
        _CONTRACT + "from intergrax.agents.agent_contract import Agent\n"
        "class Other(Agent):\n    def get_contract(self):\n        return AgentContract(id='a')",
        "runtime_contract",
    ),
}


def _codes(tmp_path: Path, files: dict[str, bytes]) -> tuple[set[str], set[str]]:
    tree = snapshot(tmp_path, files)
    return (
        {finding.code.rsplit(".", 1)[-1] for finding in escalation_findings(tree)},
        {finding.code.rsplit(".", 1)[-1] for finding in lifecycle_findings(tree)},
    )


def test_clean_reference_has_no_finding(tmp_path: Path) -> None:
    assert _codes(tmp_path, reference_files()) == (set(), set())


def test_reading_a_variable_of_the_environment_has_no_finding(tmp_path: Path) -> None:
    code = "import os\nA = os.environ.get('A')\nB = os.environ['B'] if 'B' in os.environ else os.path.sep\n"
    assert _codes(tmp_path, appended(DOMAIN_MODULE, code)) == (set(), set())


def test_a_field_named_like_a_module_has_no_finding(tmp_path: Path) -> None:
    code = "def f(error, item, page):\n    return error.code, item.inspect(), item.marshal(), page.gc\n"
    assert _codes(tmp_path, appended(DOMAIN_MODULE, code)) == (set(), set())


def test_an_annotation_that_names_a_type_has_no_finding(tmp_path: Path) -> None:
    code = (
        "from typing import Annotated, Literal\nfrom pydantic import BaseModel, Field\n"
        "class Row(BaseModel):\n    kind: Literal['a b', 'c'] = 'c'\n    other: 'Row | None' = None\n"
        "    size: Annotated[int, Field(ge=1, description='size(x)')] = 1\n"
        "    many: list['Row'] | tuple[int, ...] | None = None\n"
        "    both: 'dict[str, list[Row]] | None' = None\n"
        "def f(value):\n    match value:\n        case int(x) | str(x):\n            return x\n"
    )
    assert _codes(tmp_path, appended(DOMAIN_MODULE, code)) == (set(), set())


_MODELS = "agents/matcher/steps/shapes.py"


def test_an_annotation_is_followed_into_another_module(tmp_path: Path) -> None:
    code = b"from .shapes import T, Good\nclass A:\n    x: T\n    y: Good\n"
    files = reference_files() | {"agents/matcher/steps/more.py": code}
    harmless = b"class Good:\n    pass\nT = Good\n"
    assert _codes(tmp_path / "a", files | {_MODELS: harmless}) == (set(), set())
    assert "dynamic_code" in _codes(tmp_path / "b", files | {_MODELS: harmless + b"T = 'eval(1)'\n"})[0]
    assert "dynamic_code" in _codes(tmp_path / "c", files | {_MODELS: b"class Good:\n    pass\n"})[0]


@pytest.mark.parametrize(
    "code",
    [
        "me.int = TEXT\nclass A(BaseModel):\n    x: int\n",
        "from datetime import date\ndef f(c):\n    c.date = TEXT\nf(me)\nclass A(BaseModel):\n    x: date\n",
        "me.int = TEXT\ntype X = int\nclass A(BaseModel):\n    x: X\n",
    ],
)
def test_a_name_written_to_its_own_module_is_rejected(tmp_path: Path, code: str) -> None:
    """Annotations of this module are not postponed: each is evaluated where it stands."""
    head = "from pydantic import BaseModel\nfrom agents.matcher.steps import shapes as me\nTEXT = 'eval(1)'\n"
    files = reference_files() | {_MODELS: (head + code).encode()}
    assert "dynamic_code" in _codes(tmp_path, files)[0]


def test_a_name_that_branches_at_every_step_ends(tmp_path: Path) -> None:
    code = "class A:\n    x: N\n" + "".join(f"N = N.a{number}\n" for number in range(40))
    assert "dynamic_code" in _codes(tmp_path, appended(DOMAIN_MODULE, code))[0]


@pytest.mark.parametrize(
    "code",
    [
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Point:\n    x: int\n    y: int\n"
        "def f(m):\n    match m:\n        case Point(x, y):\n            return x + y\n",
        "from typing import NamedTuple\nclass Point(NamedTuple):\n    x: int\n"
        "def f(m):\n    match m:\n        case Point(x):\n            return x\n",
        "from typing import Annotated\nfrom pydantic import BaseModel, Field\n"
        "class A(BaseModel):\n    x: 'Annotated[int, Field(ge=-1)]' = 1\n",
        "from datetime import date\nclass A:\n    date: date | None = None\n"
        "def f(day: date) -> date:\n    return day\n"
        "def g(row, value):\n    row.day = value\n",
        "from typing import TypeAlias\nclass Row:\n    pass\nRows: TypeAlias = 'list[Row] | None'\n"
        "def f(rows: Rows) -> Rows:\n    return rows\n",
        "from typing import Generic, NewType, ParamSpec, TypeVar\nT = TypeVar('T', bound='Row')\n"
        "Key = NewType('Key', str)\n"
        "P = ParamSpec('P')\nclass Row:\n    pass\nclass Box(Generic[T]):\n    item: T\n"
        "def f(box: Box[Row], key: Key, *args: P.args, **kwargs: P.kwargs) -> Box['Row']:\n    return Box[Row]()\n",
        "class Box[T: int]:\n    item: T\ntype Boxes[T: int] = list[Box[T]]\n"
        "def f[T: int](x: T) -> Boxes[T]:\n    return [x]\n",
        "from collections import namedtuple\nPair = namedtuple('Pair', 'a b')\n"
        "def f(pair: Pair) -> Pair:\n    return pair\n",
        "from enum import Enum\nclass Color(Enum):\n    RED = 'a red'\n"
        "def f(name: str) -> Color:\n    return Color[name]\n",
        "try:\n    from typing import Literal\nexcept ImportError:\n    from typing_extensions import Literal\n"
        "def f(x: Literal['a b']) -> None:\n    pass\n",
        "from pydantic import BaseModel, conint, conlist\nclass A(BaseModel):\n    x: conint(ge=1)\n"
        "    y: conlist(int, min_length=1)\n",
        "from typing import NamedTuple, TypedDict\nT = TypedDict('T', {'a': int, 'b': 'list[str]'}, total=False)\n"
        "N = NamedTuple('N', [('a', int)])\nclass A:\n    x: T\n    y: N\n",
        "from pydantic import BaseModel\nclass A(BaseModel):\n    x: 'B | None' = None\n"
        "class B(BaseModel):\n    y: int = 1\nA.model_rebuild()\n",
        "from pydantic import BaseModel, ConfigDict\nclass A(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid', frozen=True)\n    x: 'B'\n"
        "class B(BaseModel):\n    model_config = {'extra': 'forbid'}\nA.model_rebuild(force=True)\n",
        "from pydantic import BaseModel\ndef make() -> type[BaseModel]:\n    class T:\n        pass\n"
        "    class A(BaseModel):\n        x: 'T'\n    return A\n"
        "def other() -> type:\n    T = int\n    return T\n",
        "from pydantic import BaseModel, validate_call\nfrom pydantic.dataclasses import dataclass\n"
        "@dataclass(config={'extra': 'forbid'})\nclass A:\n    x: 'int'\n"
        "@validate_call\ndef f(x: 'A') -> int:\n    return x.x\n"
        "@validate_call(config={'extra': 'forbid'})\ndef g(x: 'A') -> int:\n    return x.x\n",
        "class Outer:\n    class Inner:\n        pass\n    item: Inner\n"
        "def f(x: Outer.Inner, y: 'Outer.Inner') -> None:\n    pass\n",
    ],
)
def test_a_type_written_in_an_ordinary_way_has_no_finding(tmp_path: Path, code: str) -> None:
    assert _codes(tmp_path, appended(DOMAIN_MODULE, code)) == (set(), set())


@pytest.mark.parametrize("name", sorted(ESCALATIONS))
def test_injected_escalation_is_rejected(tmp_path: Path, name: str) -> None:
    code, expected = ESCALATIONS[name]
    assert expected in _codes(tmp_path, appended(DOMAIN_MODULE, code))[0]


@pytest.mark.parametrize("name", sorted(LIFECYCLES))
def test_injected_contract_is_rejected(tmp_path: Path, name: str) -> None:
    code, expected = LIFECYCLES[name]
    assert expected in _codes(tmp_path, appended(DOMAIN_MODULE, code))[1]


def test_redefined_contract_builder_is_rejected(tmp_path: Path) -> None:
    files = appended(AGENT_MODULE, "def build_agent_contract():\n    return None")
    assert "runtime_contract" in _codes(tmp_path, files)[1]


def test_agent_package_without_contract_is_rejected(tmp_path: Path) -> None:
    files = reference_files()
    del files["agents/matcher/contract.py"]
    assert "contract_missing" in _codes(tmp_path, files)[1]
