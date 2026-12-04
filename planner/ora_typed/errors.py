"""Typed refusals: one ``ToolRefused`` subclass per kind of error code, each with the fix the host's answer implies.

The host's error envelope (``ora.agent.error_classes.ToolError.as_dict``) carries ``code``, ``message``,
``retryable``, ``field``, ``received``, ``constraints``, ``infrastructure`` and, for an argument refusal,
``retry_requires_changed_arguments``. ``refused(tool, answer)`` raises the subclass its code names (``KINDS``; else the
envelope's own flags decide), with every field as an attribute and ``fix``: one sentence of what to change, built from
the envelope (``FIXES``, by kind). ``str(error)`` is the tool, the message, the code and field, and the fix.

``InvalidArguments`` is also a ``TypeError``: the library raises it itself, before anything is sent, for a call that
does not fit the function's signature or the tool's input schema (``schema.py``), naming the parameter, what it got
and what it takes. ``except ToolRefused`` and ``except TypeError`` both catch it.

A refusal the library makes itself (``invalid``: ``local`` True) is still on the command's record: the entry points
(``tools.<name>``, ``vision``, ``query``, ``explain``; ``reporting``) send it, once, as the ``refused`` op, which the
host lists in the script's ``calls`` with ``refused_locally`` and counts against nothing (``runtime.refused_locally``),
so a refused call is on the record whichever side refused it. A name of no tool (``tools.<name>``) is reported so too
(``unknown``).
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Callable, TypeVar


class ToolRefused(Exception):
    """A call refused before it ran, or that failed: ``tool``, ``code``, ``message``, ``field`` (the argument at
    fault), ``received``, ``constraints`` (the rule it broke), ``retryable``, ``fix`` (what to change, one sentence),
    ``answer`` (the host's whole answer) and ``result`` (its typed result: ``summary``, ``hint``, ``explain``)."""

    tool: str
    code: str | None
    message: str
    field: str | None
    received: Any
    constraints: dict[str, Any]
    retryable: bool | None
    fix: str
    answer: dict[str, Any]
    result: Any

    def __init__(self, tool: str, answer: Mapping[str, Any], *, result: Any = None) -> None:
        error = answer.get("error") if isinstance(answer.get("error"), Mapping) else {}
        self.tool = self.name = str(tool)
        self.code = error.get("code") if isinstance(error.get("code"), str) else None
        self.message = str(error.get("message") or error.get("code") or "refused")
        self.field = error.get("field") if isinstance(error.get("field"), str) else None
        self.received = error.get("received")
        self.constraints = dict(error.get("constraints")) if isinstance(error.get("constraints"), Mapping) else {}
        self.retryable = error.get("retryable") if isinstance(error.get("retryable"), bool) else None
        self.answer = dict(answer)
        self.result = result
        #: The library refused it itself and sent nothing (``invalid``); False for the host's refusal.
        self.local = answer.get("local") is True
        self.fix = _fix(type(self), self)
        super().__init__(str(self))

    @property
    def summary(self) -> str | None:
        """The refused call's one line (a planner's refusal: what stopped it and what near it works)."""
        return getattr(self.result, "summary", None)

    @property
    def hint(self) -> dict[str, Any] | None:
        """Where a refused move's refusal names an orientation that solves: the same call's arguments with it."""
        return getattr(self.result, "hint", None)

    def __str__(self) -> str:
        where = ", ".join(item for item in (self.code, f"field {self.field}" if self.field else None) if item)
        return f"{self.tool}: {self.message}" + (f" [{where}]" if where else "") + (f". Fix: {self.fix}" if self.fix
                                                                                  else "")


class InvalidArguments(ToolRefused, TypeError):
    """The call's arguments do not fit what the function takes: a missing, unknown or misspelt one, a wrong type, a
    value outside what is allowed. Raised before the call is sent (nothing is recorded or counted) or by the host."""


class StaleTarget(ToolRefused):
    """A ``target_ref``, point or candidate from an earlier observation: every action publishes a new one."""


class MotionRefused(ToolRefused):
    """The planner or the Supervisor refused a move without moving: unreachable, blocked, outside the workspace,
    or not admitted now. ``summary`` and ``hint`` say what near it would work."""


class TrajectoryRefused(MotionRefused):
    """A trajectory or jaw command (``robot.follow_joint_trajectory``, ``robot.gripper_command``) refused before
    anything ran: ``code`` says which (the session's checks: ``self_collision``, ``table_collision``,
    ``inter_arm_collision``, ``trajectory_joint_limit``,
    ``trajectory_start_discontinuous``, ``trajectory_step_exceeds_limit``, ``trajectory_over_budget``,
    ``guards_not_accepted``; the library's: ``trajectory_invalid_joints``, ``trajectory_invalid_goal``),
    ``constraints`` where, and ``error_code`` control_msgs' (``INVALID_JOINTS`` -2 for the joint names, else
    ``INVALID_GOAL`` -1). Not in ``KINDS``: those calls raise it for their own refusals, and no tool's refusal changes
    class."""

    #: control_msgs/action/FollowJointTrajectory's codes of a goal refused before it runs.
    INVALID_GOAL, INVALID_JOINTS = -1, -2

    @property
    def error_code(self) -> int:
        """control_msgs' code of the refusal: ``INVALID_JOINTS`` for the joint names, else ``INVALID_GOAL``."""
        return self.INVALID_JOINTS if self.code == "trajectory_invalid_joints" else self.INVALID_GOAL


class LimitReached(ToolRefused):
    """The command spent its allowance (actions, calls, queries) or the turn ended: end the command."""


class NotFromScripts(ToolRefused):
    """Something a script cannot do here: a tool that is the model's own, a read this surface does not serve."""


class RobotBusy(ToolRefused):
    """An action runs or waits, so a world-changing call cannot start now."""


class ServiceFault(ToolRefused):
    """The harness, a model service or a sensor failed, not the request."""


#: A code's kind, where the code alone says it; any other code goes by the envelope's flags (``refused``).
KINDS: dict[str, type[ToolRefused]] = {
    **dict.fromkeys(("invalid_arguments", "invalid_motion_arguments", "invalid_servo_delta", "invalid_tool_call",
                     "out_of_bounds", "unknown_section", "unknown_tool", "unknown_function", "unknown_part",
                     "unknown_query", "unknown_call", "not_a_motion", "mixed_interactions",
                     "unsupported_motion_extension", "ignore_objects_unavailable"), InvalidArguments),
    **dict.fromkeys(("stale_observation", "stale_point", "stale_candidate_observation", "stale_preview",
                     "target_ref_unavailable", "world_changed_by_script"), StaleTarget),
    # Every refusal of a move before it moves (the toolkit's plan verdicts, ``motion_run/preview.VERDICT_CODES``: the
    # planner's reasons, ``motion_plan/checks.PLANNER_REFUSALS``, the path screen's, the support and contact checks,
    # the paced line's; a recovery's, ``motion_plan/recovery.REFUSAL_CODES``, and its nothing-to-retrace codes), the
    # Supervisor's refusal of an action, and a grasp's unreachable pregrasp. ``mixed_interactions``, a request's
    # labels, is an argument refusal above.
    **dict.fromkeys(("planner_failed", "plan_rejected", "workspace_bounds", "goal_unreachable", "goal_in_collision",
                     "goal_below_support", "start_in_collision", "start_outside_limits", "path_blocked",
                     "self_collision", "table_collision", "inter_arm_collision", "path_below_support",
                     "contact_path_blocked", "paced_path_unreachable", "paced_path_joint_jump",
                     "paced_path_wrist_unwind", "paced_motion_budget", "route_contact_approach_exceeds_local_bound",
                     "shared_motion_unreachable", "shared_motion_relative_drift", "ignore_objects_no_support",
                     "insufficient_depth_support", "recovery_self_collision_path", "recovery_table_collision_path",
                     "recovery_inter_arm_collision_path", "recovery_path_below_support", "retrace_arm_off_path",
                     "retrace_not_recorded", "retrace_nothing_to_undo", "grasp_pregrasp_unreachable",
                     "script_action_refused", "action_refused", "action_not_started", "target_unreachable",
                     # the YAM station's checks of a move it planned and did not make, as its receipt's effect and
                     # its own refusal name them (``session_core/receipt_projection._station_check``)
                     "target_in_collision", "target_ik_unreachable", "target_below_table_clearance",
                     "inter_arm_clearance", "joint_limit", "ik_branch_jump"),
                    MotionRefused),
    **dict.fromkeys(("script_action_limit", "script_call_limit", "script_query_limit", "script_show_limit", "turn_ended",
                     "turn_must_end", "episode_terminal", "action_pending_fresh_observation"), LimitReached),
    **dict.fromkeys(("script_tool_unavailable", "script_lifecycle_unavailable", "tool_unavailable",
                     "dry_run_unavailable", "query_unavailable", "op_unavailable", "start_unavailable",
                     "no_explanation"), NotFromScripts),
    **dict.fromkeys(("robot_busy", "queue_full"), RobotBusy),
}

#: The fix each kind says, from the envelope's fields (``{argument}``, ``{tool}``, ``{function}``: the tool as a script
#: calls it).
FIXES: dict[type[ToolRefused], str] = {
    InvalidArguments: "{argument}; inspect.signature({function}) and /ora/robot.pyi show what it takes",
    StaleTarget: ("segment the object again on the current observation (tools.vision_ground or tools.vision_segment) "
                  "and use the new target_ref: a target_ref, point or candidate belongs to the observation it was "
                  "made on"),
    MotionRefused: ("read .summary (what stopped it and what near it works) and, where it is not None, .hint (the "
                    "same call with an orientation that solves: tools.{tool}(**error.hint)); change what the move "
                    "rests on before calling again"),
    TrajectoryRefused: ("nothing ran: plan, retime or check the path again as the message says (start it at the "
                        "measured joints, robot.joint_state(arm)) and follow the new trajectory"),
    LimitReached: "end this command; the next one starts on a fresh observation with a fresh allowance",
    NotFromScripts: "call it directly as your own tool, outside the script, or do it in the script's own code",
    RobotBusy: "wait for the running action to end, or stop it first",
    ServiceFault: "it is not the request: call once more, and if it fails again report_issue and go on without it",
    ToolRefused: "the message says why; robot.explain(error) says what the call did",
}
#: ``script_query_limit``'s own fix: the queries are what ran out, not the command's actions.
QUERY_FIX = "spend fewer queries and dry runs in one command (allowance_left.queries says what is left)"


def kind(answer: Mapping[str, Any]) -> type[ToolRefused]:
    """The ``ToolRefused`` subclass of an answer's error: by its code (``KINDS``), else an argument refusal
    (``retry_requires_changed_arguments``) is ``InvalidArguments`` and an infrastructure one ``ServiceFault``."""

    error = answer.get("error") if isinstance(answer.get("error"), Mapping) else {}
    code = error.get("code")
    if isinstance(code, str) and code in KINDS:
        return KINDS[code]
    if error.get("infrastructure") is True:
        return ServiceFault
    if error.get("retry_requires_changed_arguments") is True:
        return InvalidArguments
    if isinstance(code, str) and code.startswith("stale_"):
        return StaleTarget
    return ToolRefused


def refused(tool: str, answer: Mapping[str, Any], *, result: Any = None) -> ToolRefused:
    """The typed refusal of a refused answer (raise it)."""

    return kind(answer)(tool, answer, result=result)


def invalid(tool: str, message: str, *, field: str | None = None, received: Any = None,
            constraints: Mapping[str, Any] | None = None) -> InvalidArguments:
    """The library's own refusal of a call it does not send."""

    return InvalidArguments(tool, {"ok": False, "local": True, "error": {
        "code": "invalid_arguments", "message": message, "retryable": True, "field": field, "received": received,
        "constraints": dict(constraints or {}), "retry_requires_changed_arguments": True}})


#: How many of the library's own refusals one program reports; the host lists at most its own share per command.
REPORTED_MAX = 64
#: How much of a refusal's message the report carries.
REPORTED_CHARS = 300
_reported = {"count": 0}


def _send(name: str, code: str, field: str | None, message: str) -> None:
    if _reported["count"] >= REPORTED_MAX:
        return
    _reported["count"] += 1
    try:
        from . import wire

        wire.exchange({"op": "refused", "name": name, "code": code, "field": field,
                       "message": message[:REPORTED_CHARS]})
    except Exception:  # noqa: BLE001 - the record is not worth the script: no host here, or it went away
        pass


def report(error: BaseException) -> None:
    """Put a refusal the library made itself (``local``) on the command's record, once (the ``refused`` op); a
    refusal of the host's is on it already. Never raises."""

    if isinstance(error, ToolRefused) and error.local and not getattr(error, "reported", False):
        error.reported = True
        _send(error.tool, str(error.code or "invalid_arguments"), error.field, error.message)


def unknown(name: str, message: str) -> None:
    """Put a name of no tool (``tools.<name>``) on the command's record, as ``unknown_tool``."""

    _send(str(name), "unknown_tool", None, message)


Function = TypeVar("Function", bound=Callable[..., Any])


def reporting(function: Function) -> Function:
    """An entry point whose own refusals are on the record (``report``): what it raises, unchanged."""

    @functools.wraps(function)
    def call(*positional: Any, **keywords: Any) -> Any:
        try:
            return function(*positional, **keywords)
        except ToolRefused as error:
            report(error)
            raise

    return call  # type: ignore[return-value]


def _allowed(constraints: Mapping[str, Any]) -> str | None:
    """What a refusal's constraints allow, in words."""

    for key in ("allowed", "enum"):
        values = constraints.get(key)
        if isinstance(values, (list, tuple)) and values:
            return "one of " + ", ".join(repr(value) for value in values[:12]) + (" ..." if len(values) > 12 else "")
    nearest = constraints.get("nearest")
    if isinstance(nearest, (list, tuple)) and nearest:
        return "the nearest: " + ", ".join(str(item) for item in nearest)
    bounds = [f"{word} {constraints[key]}" for key, word in (
        ("minimum", ">="), ("maximum", "<="), ("exclusiveMinimum", ">"), ("exclusiveMaximum", "<"),
        ("minItems", "at least items:"), ("maxItems", "at most items:"), ("minLength", "at least characters:"),
        ("maxLength", "at most characters:"), ("type", "of type")) if key in constraints]
    return ", ".join(bounds) or None


def _fix(cls: type[ToolRefused], error: ToolRefused) -> str:
    if error.code == "script_query_limit":
        return QUERY_FIX
    template = next((FIXES[base] for base in cls.__mro__ if base in FIXES), FIXES[ToolRefused])
    allowed = _allowed(error.constraints)
    arguments = error.constraints.get("arguments")
    if isinstance(arguments, list):  # the call's own argument names: one is unknown, missing or given twice
        argument = f"call it with the arguments it takes ({', '.join(map(str, arguments))})"
    elif error.field and allowed:
        argument = f"give {error.field} {allowed}"
    elif error.field:
        argument = f"change {error.field} as the message says"
    else:
        argument = "change the arguments as the message says" + (f" ({allowed})" if allowed else "")
    # A tool is ``tools.<name>``; a library function names itself in full (``robot.checks.contact_path``).
    function = error.tool if error.tool.startswith("robot.") else f"tools.{error.tool}"
    return template.format(tool=error.tool, argument=argument, function=function)


__all__ = ["FIXES", "InvalidArguments", "KINDS", "LimitReached", "MotionRefused", "NotFromScripts", "RobotBusy",
           "ServiceFault", "StaleTarget", "ToolRefused", "TrajectoryRefused", "invalid", "kind", "refused", "report",
           "reporting", "unknown"]
