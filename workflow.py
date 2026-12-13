"""A patient-scoped X-ray workflow with an explicit physician review checkpoint."""

from contextlib import contextmanager
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from sqlite3 import Error as SQLiteError
from typing import Literal, TypedDict

from httpx import HTTPError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith import tracing_context
from ollama import ResponseError
from PIL import Image

import database
import medgemma
import rag


class WorkflowInput(TypedDict, total=False):
    patient_id: int
    current_examination_id: int
    current_examination_date: str
    mode: Literal["analysis_only", "automatic", "manual"]
    manual_examination_id: int


class ReportReference(TypedDict):
    report_id: int
    date: str


class HistoricalExcerpt(ReportReference):
    text: str


class ReviewDecision(TypedDict, total=False):
    action: Literal["approve", "edit_and_approve", "reject"]
    report: str


class WorkflowError(TypedDict):
    stage: str
    message: str


class WorkflowState(WorkflowInput, total=False):
    current_image_reference: str
    initial_findings: str
    previous_reports: list[ReportReference]
    historical_context: list[HistoricalExcerpt]
    source_report_ids: list[int]
    previous_image_reference: str
    previous_image_report: ReportReference
    comparison_result: str
    comparison_note: str
    draft_report: str
    physician_feedback: ReviewDecision
    approval_status: Literal["pending", "approved", "rejected"]
    saved_examination_id: int
    reviewed_examination_id: int
    error: WorkflowError


STAGES = {
    "validate_input": "Validating input",
    "analyze_xray": "Analyzing the current X-ray",
    "check_history": "Checking approved examination history",
    "retrieve_history": "Retrieving relevant report excerpts",
    "compare_examinations": "Comparing prior and current X-rays",
    "generate_draft": "Preparing the structured draft",
    "physician_review": "Waiting for physician review",
    "save_approved_report": "Saving the approved report",
}
MODES = {"analysis_only": "Analysis only", "automatic": "Automatic comparison", "manual": "Manual comparison"}
COMPARISON_REQUIREMENT = "At least two X-rays from different examination dates are required for comparison."
MODEL_ERRORS = (ConnectionError, HTTPError, ResponseError)
IMAGE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def _private_directory():
    directory = database.DB_PATH.parent / "workflow"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


def _upload_reference(thread_id):
    return f"workflow/{sha256(thread_id.encode()).hexdigest()}.upload"


def _image_path(reference):
    root = database.DB_PATH.parent.resolve()
    path = (root / reference).resolve()
    if path.parent not in (root / "xrays", root / "workflow"):
        raise ValueError("Invalid X-ray location.")
    return path


def stage_upload(thread_id, image_bytes):
    """Store a run's upload privately with a server-generated filename."""
    _private_directory()
    path = _image_path(_upload_reference(thread_id))
    try:
        with path.open("xb") as upload:
            upload.write(image_bytes)
    except FileExistsError:
        raise
    except OSError:
        path.unlink(missing_ok=True)
        raise


def remove_upload(thread_id):
    _image_path(_upload_reference(thread_id)).unlink(missing_ok=True)


def _read_image(reference):
    return _image_path(reference).read_bytes()


def _read_verified_image(reference):
    image_bytes = _read_image(reference)
    with Image.open(BytesIO(image_bytes)) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Expected a PNG or JPEG.")
        image.load()
    return image_bytes


def _failure(stage, message):
    return {"error": {"stage": stage, "message": message}}


def _model_failure(stage, error):
    if isinstance(error, ResponseError) and error.status_code == 404:
        return _failure(stage, "A required Ollama model is missing. Check the MedGemma and embedding model tags.")
    return _failure(stage, "Ollama could not complete this stage. Check that Ollama is running, then start a new run.")


def is_earlier_examination(row, examination_date, current_reference):
    return row["date"] < examination_date and row["image_path"] != current_reference


def earlier_examinations(patient_id, examination_date, current_reference):
    # SQLite orders by date and then descending ID. Equal dates never establish temporal order.
    return [
        row for row in database.get_patient_history(patient_id)
        if is_earlier_examination(row, examination_date, current_reference)
    ]


def readable_examinations(examinations):
    for row in examinations:
        if row["image_path"]:
            try:
                _read_verified_image(row["image_path"])
            except IMAGE_ERRORS:
                continue
            yield row


def validate_input(state: WorkflowState, config: RunnableConfig):
    patient_id = state.get("patient_id")
    if type(patient_id) is not int or not 0 < patient_id < 2**63 or not database.patient_exists(patient_id):
        return _failure("validate_input", "Select an existing patient.")

    examination_id = state.get("current_examination_id")
    mode = state.get("mode", "automatic" if examination_id is not None else "analysis_only")
    if not isinstance(mode, str) or mode not in MODES:
        return _failure("validate_input", "Select a valid workflow mode.")
    if mode != "analysis_only" and examination_id is None:
        return _failure("validate_input", "Select a saved current examination for comparison.")
    if mode == "analysis_only" and examination_id is not None:
        return _failure("validate_input", "Upload a new X-ray for Analysis only.")
    if examination_id is None:
        reference = _upload_reference(config["configurable"]["thread_id"])
        examination_date = state.get("current_examination_date")
    else:
        if type(examination_id) is not int:
            return _failure("validate_input", "Select an examination belonging to this patient.")
        examination = next(
            (row for row in database.get_patient_history(patient_id) if row["id"] == examination_id), None,
        )
        if examination is None:
            return _failure("validate_input", "Select an examination belonging to this patient.")
        reference = examination["image_path"]
        examination_date = examination["date"]

    try:
        examination_date = database.examination_date_text(examination_date)
    except ValueError as error:
        return _failure("validate_input", str(error))

    if not reference:
        return _failure("validate_input", "Select or upload an examination with a saved X-ray.")
    try:
        _read_verified_image(reference)
    except IMAGE_ERRORS:
        return _failure("validate_input", "The current X-ray is missing or invalid. Use a valid PNG or JPEG.")
    manual_id = state.get("manual_examination_id")
    if mode == "automatic" and not any(readable_examinations(earlier_examinations(patient_id, examination_date, reference))):
        return _failure("validate_input", COMPARISON_REQUIREMENT)
    if mode == "manual":
        earlier = earlier_examinations(patient_id, examination_date, reference)
        selected = next((row for row in earlier if row["id"] == manual_id), None)
        if type(manual_id) is not int or selected is None:
            return _failure("validate_input", "Select an examination for this patient with a strictly earlier date.")
        if not any(readable_examinations((selected,))):
            return _failure("validate_input", "The selected earlier X-ray is no longer readable.")
    return {"current_image_reference": reference, "current_examination_date": examination_date, "mode": mode}


def analyze_current_xray(state: WorkflowState):
    try:
        findings = medgemma.analyze_xray(_read_image(state["current_image_reference"]))
    except MODEL_ERRORS as error:
        return _model_failure("analyze_xray", error)
    except IMAGE_ERRORS:
        return _failure("analyze_xray", "The current X-ray could not be opened.")
    findings = medgemma.LEADING_REASONING.sub("", findings.lstrip(), count=1).strip()
    if not findings or any(marker in findings for marker in medgemma.REASONING_MARKERS):
        return _failure("analyze_xray", "MedGemma did not return complete image findings. Start a new run to retry.")
    return {"initial_findings": findings}


def check_history(state: WorkflowState):
    earlier = earlier_examinations(state["patient_id"], state["current_examination_date"], state["current_image_reference"])
    result = {"previous_reports": [
        {"report_id": row["id"], "date": row["date"]} for row in earlier if row["status"] == "approved"
    ]}
    if state.get("mode") == "manual":
        earlier = [row for row in earlier if row["id"] == state.get("manual_examination_id")]
    for row in readable_examinations(earlier):
        result["previous_image_reference"] = row["image_path"]
        result["previous_image_report"] = {"report_id": row["id"], "date": row["date"]}
        return result
    if state.get("mode") == "manual":
        return _failure("check_history", "The selected earlier X-ray is no longer available for comparison.")
    return _failure("check_history", COMPARISON_REQUIREMENT)


def retrieve_history(state: WorkflowState):
    report_ids = {report["report_id"] for report in state["previous_reports"]}
    documents = rag.load_approved_reports(state["patient_id"], report_ids=report_ids)
    try:
        excerpts = rag.retrieve_report_excerpts(documents, state["initial_findings"])
    except MODEL_ERRORS as error:
        return _model_failure("retrieve_history", error)
    sources = [
        {"report_id": excerpt.metadata["report_id"], "date": excerpt.metadata["date"], "text": excerpt.page_content}
        for excerpt in excerpts
    ]
    return {"historical_context": sources, "source_report_ids": list(dict.fromkeys(s["report_id"] for s in sources))}


def compare_examinations(state: WorkflowState):
    prior = state["previous_image_report"]
    examinations = {row["id"]: row for row in database.get_patient_history(state["patient_id"])}
    current = examinations.get(state.get("current_examination_id"))
    previous = examinations.get(prior["report_id"])
    if (
        current is None or previous is None
        or current["date"] != state["current_examination_date"] or previous["date"] != prior["date"]
        or current["image_path"] != state["current_image_reference"]
        or previous["image_path"] != state["previous_image_reference"]
        or not is_earlier_examination(previous, current["date"], current["image_path"])
    ):
        return _failure("compare_examinations", "A selected examination changed or is no longer available.")
    try:
        comparison = medgemma.compare_xrays(
            _read_verified_image(previous["image_path"]),
            _read_verified_image(current["image_path"]),
        )
    except MODEL_ERRORS as error:
        return _model_failure("compare_examinations", error)
    except IMAGE_ERRORS:
        return _failure("compare_examinations", "One of the selected X-rays could not be opened.")
    return {"comparison_result": comparison}


def generate_draft(state: WorkflowState):
    sources = state.get("historical_context", [])
    history = "\n\n".join(f"[Report {item['report_id']}] ({item['date']})\n{item['text']}" for item in sources)
    if not history:
        history = (
            "Historical retrieval was skipped in Analysis only mode."
            if state.get("mode") == "analysis_only" else "No earlier approved excerpts were retrieved."
        )
    previous = state.get("previous_image_report")
    if previous and state.get("comparison_result"):
        comparison = f"Prior image from examination #{previous['report_id']} ({previous['date']}).\n\n{state['comparison_result']}"
    elif previous:
        comparison = "MedGemma did not return a complete comparison."
    elif state.get("mode") == "analysis_only":
        comparison = "Image comparison was skipped in Analysis only mode."
    else:
        comparison = state.get("comparison_note", "No earlier examination with a readable X-ray was available.")
    draft = (
        "## Findings from the current X-ray\n" + state["initial_findings"]
        + "\n\n## Previous findings from approved reports\n" + history
        + "\n\n## Potential changes on image comparison\n" + comparison
        + "\n\n## Uncertainties\nCurrent findings and any interval changes are tentative. "
        "Review the source images and consider projection and image quality. "
        "Historical excerpts describe earlier examinations."
    )
    return {"draft_report": draft, "approval_status": "pending"}


def physician_review(_state: WorkflowState):
    request = {"message": "Review the unverified draft before saving."}
    while True:
        decision = interrupt(request)
        if isinstance(decision, dict):
            action = decision.get("action")
            if action in ("approve", "reject") and set(decision) == {"action"}:
                status = "approved" if action == "approve" else "rejected"
                return {"physician_feedback": {"action": action}, "approval_status": status}
            report = decision.get("report")
            if action == "edit_and_approve" and set(decision) == {"action", "report"}:
                if isinstance(report, str) and report.strip():
                    report = report.strip()
                    return {
                        "physician_feedback": {"action": action, "report": report},
                        "approval_status": "approved",
                    }
        request = {"message": "Choose approve, edit and approve with a nonempty report, or reject."}


def save_approved_report(state: WorkflowState, config: RunnableConfig):
    feedback = state.get("physician_feedback", {})
    if state.get("approval_status") != "approved" or feedback.get("action") not in ("approve", "edit_and_approve"):
        return _failure("save_approved_report", "Explicit approval is required to save this report.")
    thread_id = config["configurable"]["thread_id"]
    patient_id = state["patient_id"]
    try:
        existing = database.get_workflow_examination_id(patient_id, thread_id)
        if existing is not None:
            return {"saved_examination_id": existing}
        source = state["current_image_reference"]
        current_id = state.get("current_examination_id")
        if current_id is not None:
            # Review is already checkpointed. Keep the original examination and report intact.
            if not any(
                row["id"] == current_id and row["image_path"] == source and row["date"] == state["current_examination_date"]
                for row in database.get_patient_history(patient_id)
            ) or not _image_path(source).is_file():
                return _failure("save_approved_report", "The current examination changed or is no longer available.")
            return {"reviewed_examination_id": current_id}
        examination_id = database.save_examination(
            patient_id, feedback.get("report", state["draft_report"]), "approved",
            examination_date=date.fromisoformat(state["current_examination_date"]), workflow_id=thread_id,
            image_bytes=_read_image(source),
        )
    except (OSError, ValueError, SQLiteError):
        return _failure("save_approved_report", "The approved report could not be saved to SQLite.")
    return {"saved_examination_id": examination_id}


def _after_history_check(state: WorkflowState):
    if state.get("previous_reports"):
        return "retrieve_history"
    return _after_retrieval(state)


def _after_analysis(state: WorkflowState):
    if state.get("error"):
        return END
    if state.get("mode") == "analysis_only":
        return "generate_draft"
    return "check_history"


def _after_retrieval(state: WorkflowState):
    if state.get("error"):
        return END
    return "compare_examinations" if state.get("previous_image_reference") else "generate_draft"


def build_workflow(checkpointer):
    builder = StateGraph(WorkflowState, input_schema=WorkflowInput)
    builder.add_node("validate_input", validate_input)
    builder.add_node("analyze_xray", analyze_current_xray)
    builder.add_node("check_history", check_history)
    builder.add_node("retrieve_history", retrieve_history)
    builder.add_node("compare_examinations", compare_examinations)
    builder.add_node("generate_draft", generate_draft)
    builder.add_node("physician_review", physician_review)
    builder.add_node("save_approved_report", save_approved_report)
    builder.add_edge(START, "validate_input")
    builder.add_conditional_edges(
        "validate_input", lambda state: END if state.get("error") else "analyze_xray", [END, "analyze_xray"],
    )
    builder.add_conditional_edges(
        "analyze_xray", _after_analysis, [END, "check_history", "generate_draft"],
    )
    builder.add_conditional_edges(
        "check_history", _after_history_check, [END, "retrieve_history", "compare_examinations", "generate_draft"],
    )
    builder.add_conditional_edges(
        "retrieve_history", _after_retrieval, [END, "compare_examinations", "generate_draft"],
    )
    builder.add_conditional_edges(
        "compare_examinations", lambda state: END if state.get("error") else "generate_draft", [END, "generate_draft"],
    )
    builder.add_edge("generate_draft", "physician_review")
    builder.add_conditional_edges(
        "physician_review",
        lambda state: "save_approved_report" if state["approval_status"] == "approved" else END,
        ["save_approved_report", END],
    )
    builder.add_edge("save_approved_report", END)
    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_workflow():
    path = str(_private_directory() / "checkpoints.sqlite3")
    with tracing_context(enabled=False), SqliteSaver.from_conn_string(path) as checkpointer:
        yield build_workflow(checkpointer)
