from base64 import b64encode
from datetime import date
from html import escape
from pathlib import Path
from sqlite3 import Error as SQLiteError
from uuid import uuid4

import streamlit as st
from langgraph.types import Command
from ollama import ResponseError

from database import (
    add_patient,
    approve_examination,
    delete_patient,
    get_patient_history,
    get_patients,
    init_db,
    read_xray,
    update_examination_date,
)
from medgemma import MODEL_NAME
from rag import EMBEDDING_MODEL, answer_question
from workflow import (
    COMPARISON_REQUIREMENT,
    MODES,
    STAGES,
    is_earlier_examination,
    open_workflow,
    readable_examinations,
    remove_upload,
    stage_upload,
)


ASSETS = Path(__file__).parent / "assets"
LOGO = ASSETS / "seal-mascot.png"
SECTIONS = {
    "Patients": ("groups", "Create patient records and manage the selected patient."),
    "AI Workflow": ("monitor_heart", "Analyze a chest X-ray, compare it with earlier examinations, and review the draft."),
    "Patient History": ("history", "Review past examinations, correct dates, and approve saved drafts."),
    "Ask AI (RAG)": ("forum", "Ask a question about this patient’s approved reports and inspect the sources."),
}


def go_to(section):
    st.session_state["requested_section"] = section
    st.rerun()


def patient_label(patient):
    return f"{patient['name']} (#{patient['id']}, age {patient['age']})"


def show_sidebar(patients):
    requested_section = st.session_state.pop("requested_section", None)
    if requested_section or st.session_state.get("section") not in SECTIONS:
        st.session_state["section"] = requested_section or ("AI Workflow" if patients else "Patients")
    new_patient_id = st.session_state.pop("new_patient_id", None)
    if new_patient_id in patients:
        st.session_state["selected_patient"] = new_patient_id
    with st.sidebar:
        logo = b64encode(LOGO.read_bytes()).decode("ascii")
        st.html(
            f'<div class="brand"><img src="data:image/png;base64,{logo}" alt="">'
            '<div><strong>Charles Nicolle</strong><span>AI Radiology Assistant</span></div></div>'
        )
        st.html('<p class="sidebar-label">Workspace</p>')
        section = st.radio(
            "Navigation", list(SECTIONS), key="section", width="stretch", label_visibility="collapsed",
            format_func=lambda name: f":material/{SECTIONS[name][0]}: {name}",
        )
        patient_id = None
        with st.container(key="sidebar_patient"):
            if patients:
                patient_id = st.selectbox(
                    "Select patient", list(patients), format_func=lambda item: patient_label(patients[item]),
                    key="selected_patient",
                )
        st.caption("Independent workshop project")
    previous_patient = st.session_state.get("last_selected_patient")
    if patient_id != previous_patient:
        for patient in (previous_patient, patient_id):
            st.session_state.pop(f"workflow_prior_{patient}", None)
            st.session_state.pop(f"workflow_image_{patient}", None)
        st.session_state["last_selected_patient"] = patient_id
    return section, patient_id


def show_patients(patient_id, patients):
    notice = st.session_state.pop("patient_deletion_notice", None)
    if notice is not None:
        st.success("Patient and examinations deleted.")
        if notice:
            st.warning("Some unshared X-ray or temporary workflow files could not be removed.")
    if st.session_state.pop("patient_added_notice", False):
        st.success("Patient added.")
    with st.container(key="patient_workspace"):
        intake, selected = st.columns([3, 2], gap="medium")
        with intake, st.form("new_patient", clear_on_submit=True):
            st.subheader("Add a patient", anchor=False)
            st.caption("Use fictional patient information or appropriately de-identified test data.")
            name_column, age_column = st.columns([3, 1.2], gap="small")
            name = name_column.text_input("Patient name")
            age = age_column.number_input("Age", min_value=0, step=1)
            if st.form_submit_button("Add patient", type="primary"):
                if name.strip():
                    st.session_state["new_patient_id"] = add_patient(name, age)
                    st.session_state["patient_added_notice"] = True
                    st.rerun()
                else:
                    st.error("Enter a patient name.")

        with selected, st.container(key="patient_summary"):
            st.subheader("Selected patient", anchor=False)
            if patient_id is None:
                st.caption("Add a patient to begin.")
            else:
                patient = patients[patient_id]
                st.html(
                    f'<p class="patient-name">{escape(patient["name"])}</p>'
                    '<dl class="patient-details">'
                    f'<div><dt>Patient ID</dt><dd>#{patient["id"]}</dd></div>'
                    f'<div><dt>Age</dt><dd>{patient["age"]}</dd></div></dl>'
                )
                show_patient_deletion(patient_id, patient_label(patient))


def clear_patient_workflow(patient_id):
    thread_id = st.session_state.pop(f"ai_workflow_thread_{patient_id}", None)
    if thread_id is None:
        return False
    try:
        remove_upload(thread_id)
    except (OSError, ValueError):
        return True
    return False


def show_patient_deletion(patient_id, label):
    if st.button("Delete Patient", key=f"delete_patient_{patient_id}"):
        st.session_state["confirm_delete_patient"] = patient_id
    if st.session_state.get("confirm_delete_patient") != patient_id:
        return
    st.warning(f"Permanently delete {label} and all of their examinations?")
    confirm, cancel = st.columns(2)
    if cancel.button("Cancel deletion"):
        del st.session_state["confirm_delete_patient"]
        st.rerun()
    if not confirm.button("Confirm patient deletion"):
        return
    try:
        examinations = get_patient_history(patient_id)
        cleanup_failed = delete_patient(patient_id)
    except SQLiteError:
        st.error("Could not delete the patient. Try again.")
        return
    for key in ("workflow_image", "workflow_upload", "workflow_date", "workflow_mode", "workflow_prior"):
        st.session_state.pop(f"{key}_{patient_id}", None)
    for examination in examinations:
        st.session_state.pop(f"report_{examination['id']}", None)
    upload_cleanup_failed = clear_patient_workflow(patient_id)
    st.session_state.pop("selected_patient", None)
    del st.session_state["confirm_delete_patient"]
    st.session_state["patient_deletion_notice"] = cleanup_failed or upload_cleanup_failed
    st.rerun()


def show_history(patient_id):
    history = get_patient_history(patient_id)
    if not history:
        st.info("No examinations for this patient yet.")
        return

    for examination in history:
        exam_id = examination["id"]
        status = examination["status"]
        with st.expander(f"{examination['date']} · Examination #{exam_id} · {status.title()}"):
            try:
                stored_date = date.fromisoformat(examination["date"])
            except ValueError:
                stored_date = None
            today = date.today()
            with st.form(f"examination_date_{exam_id}", enter_to_submit=False):
                new_date = st.date_input(
                    "Examination date",
                    value=stored_date if stored_date and stored_date <= today else None,
                    min_value=date.min,
                    max_value=today,
                )
                if st.form_submit_button("Save examination date"):
                    try:
                        updated = update_examination_date(patient_id, exam_id, new_date)
                    except (ValueError, SQLiteError) as error:
                        st.error(str(error) if isinstance(error, ValueError) else "Could not update the examination date.")
                    else:
                        if updated:
                            if new_date != stored_date:
                                clear_patient_workflow(patient_id)
                            st.rerun()
                        st.error("This examination is no longer available.")
            if status == "approved":
                st.caption("Approved for workshop use. AI-assisted report.")
                st.text(examination["report"])
                continue

            st.warning("Unverified draft — requires physician review.")
            with st.form(f"review_{exam_id}", enter_to_submit=False):
                report = st.text_area(
                    "Draft report", value=examination["report"], key=f"report_{exam_id}", height=200
                )
                if st.form_submit_button("Approve draft"):
                    if not report.strip():
                        st.error("Enter report text before approving.")
                    elif approve_examination(exam_id, report):
                        st.rerun()
                    else:
                        st.error("This draft is no longer available for approval. Refresh the page.")


def show_report_search(patient_id):
    with st.form(f"report_search_{patient_id}"):
        question = st.text_input("Question about the selected patient's reports")
        search = st.form_submit_button("Search reports", type="primary")

    if not search:
        return
    if not question.strip():
        st.error("Enter a question about the approved reports.")
        return

    try:
        with st.spinner("Searching approved reports…"):
            answer, sources = answer_question(patient_id, question)
    except ConnectionError:
        st.error("Could not connect to Ollama. Start it with `ollama serve` and try again.")
        return
    except ResponseError:
        st.error(
            f"Ollama could not search reports. Check that `{EMBEDDING_MODEL}` and `{MODEL_NAME}` are available."
        )
        return

    if not sources:
        st.info("This patient has no approved reports yet.")
        return

    if answer:
        st.caption("AI-generated summary for workshop use. Verify it against the report excerpts.")
        st.markdown(answer)
    else:
        st.error("MedGemma did not return a complete answer. See the report excerpts below.")
    with st.expander("Report excerpts", expanded=True):
        for source in sources:
            st.caption(f"Report #{source.metadata['report_id']} · {source.metadata['date']}")
            st.text(source.page_content)


def workflow_input(patient_id):
    examinations = {row["id"]: row for row in readable_examinations(get_patient_history(patient_id))}
    eligible_current = [
        exam_id
        for exam_id, current in examinations.items()
        if any(is_earlier_examination(row, current["date"], current["image_path"]) for row in examinations.values())
    ]
    available_modes = list(MODES) if eligible_current else ["analysis_only"]
    mode_key = f"workflow_mode_{patient_id}"
    if not eligible_current:
        if st.session_state.get(mode_key) not in available_modes:
            st.session_state.pop(mode_key, None)
        for key in ("workflow_image", "workflow_prior"):
            st.session_state.pop(f"{key}_{patient_id}", None)
    mode = st.radio(
        "Workflow mode", available_modes, index=int(bool(eligible_current)), format_func=MODES.get,
        horizontal=True, key=mode_key,
    )
    if not eligible_current:
        st.info(COMPARISON_REQUIREMENT)
    inputs = {"patient_id": patient_id, "mode": mode}
    thread_id = uuid4().hex
    if mode == "analysis_only":
        upload = st.file_uploader(
            "Upload workflow X-ray", type=["png", "jpg", "jpeg"],
            help="Use only synthetic or appropriately de-identified images.", key=f"workflow_upload_{patient_id}",
        )
        today = date.today()
        examination_date = st.date_input(
            "Workflow examination date", value=today, min_value=date.min, max_value=today,
            key=f"workflow_date_{patient_id}",
        )
        if not st.button("Start AI workflow", type="primary", disabled=upload is None or examination_date is None):
            return None
        try:
            stage_upload(thread_id, upload.getvalue())
        except (OSError, ValueError):
            st.error("Could not stage the uploaded X-ray. Try again.")
            return None
        inputs["current_examination_date"] = examination_date.isoformat()
        return thread_id, inputs

    def select_examination(label, options, key):
        if st.session_state.get(key) not in options:
            st.session_state.pop(key, None)

        def image_label(exam_id):
            row = examinations[exam_id]
            return f"{row['date']} · Examination #{exam_id}"

        return st.selectbox(label, list(options), index=None, format_func=image_label, key=key, disabled=not options)

    current_id = select_examination("Current examination", eligible_current, f"workflow_image_{patient_id}")
    current = examinations.get(current_id)
    previous_id = None
    if mode == "manual":
        earlier = [
            exam_id for exam_id, row in examinations.items()
            if current and is_earlier_examination(row, current["date"], current["image_path"])
        ]
        previous_id = select_examination("Previous examination", earlier, f"workflow_prior_{patient_id}")
    ready = current is not None and (mode == "automatic" or previous_id is not None)
    if not st.button("Start AI workflow", type="primary", disabled=not ready):
        if previous_id is not None:
            try:
                show_workflow_images(read_xray(examinations[previous_id]["image_path"]), read_xray(current["image_path"]))
            except (OSError, ValueError):
                st.info("One of the selected X-rays could not be previewed.")
        return None

    inputs["current_examination_id"] = current_id
    if previous_id is not None:
        inputs["manual_examination_id"] = previous_id
    return thread_id, inputs


def show_workflow_images(previous_image, current_image):
    with st.container(key="comparison_images"):
        previous, current = st.columns(2)
        previous.image(previous_image, caption="Earlier X-ray", width="stretch")
        current.image(current_image, caption="Current X-ray", width="stretch")


def run_workflow(graph, config, inputs):
    with st.status("Running AI workflow") as progress:
        for task in graph.stream(inputs, config, stream_mode="tasks", durability="sync"):
            if "input" in task and task["name"] in STAGES:
                label = STAGES[task["name"]]
                progress.update(label=label)
                st.write(label)
        snapshot = graph.get_state(config)
        if snapshot.values.get("error"):
            progress.update(label="Workflow stopped", state="error")
        else:
            label = "Awaiting physician review" if snapshot.interrupts else "Workflow finished"
            progress.update(label=label, state="complete")
    return snapshot


def show_workflow_steps(snapshot):
    state = snapshot.values
    result_fields = {
        "validate_input": "current_image_reference",
        "analyze_xray": "initial_findings",
        "check_history": "previous_reports",
        "retrieve_history": "historical_context",
        "compare_examinations": "comparison_result",
        "generate_draft": "draft_report",
        "physician_review": "physician_feedback",
        "save_approved_report": "saved_examination_id",
    }
    skipped = {}
    if state.get("mode") == "analysis_only" and "initial_findings" in state:
        skipped.update(dict.fromkeys(("check_history", "retrieve_history", "compare_examinations"), "Analysis only mode"))
    if state.get("previous_reports") == []:
        skipped["retrieve_history"] = "No earlier approved reports"
    if "previous_reports" in state and not state.get("previous_image_reference"):
        skipped["compare_examinations"] = "No readable X-ray from an earlier date"
    if state.get("approval_status") == "rejected":
        skipped["save_approved_report"] = "Physician rejected the draft"

    with st.expander("Workflow steps"):
        for node, label in STAGES.items():
            if state.get("error", {}).get("stage") == node:
                status = "Failed"
            elif result_fields[node] in state or (node == "save_approved_report" and "reviewed_examination_id" in state):
                status = "Executed"
            elif node in skipped:
                status = f"Skipped · {skipped[node]}"
            elif node == "physician_review" and snapshot.interrupts:
                status = "Awaiting decision"
            elif state.get("error"):
                status = "Not reached"
            else:
                status = "Pending"
            st.text(f"{label} · {status}")


def review_workflow(draft, thread_id, review_request):
    st.warning("Unverified draft — requires physician review.")
    st.caption(review_request.value["message"])
    with st.form(f"workflow_review_{thread_id}"):
        edited_report = st.text_area("Workflow draft report", value=draft, height=320)
        approve = st.form_submit_button("Approve and save workflow report", type="primary")
        reject = st.form_submit_button("Reject workflow draft")
    if reject:
        return {"action": "reject"}
    if approve:
        if not edited_report.strip():
            st.error("Enter report text before approving.")
        elif edited_report == draft:
            return {"action": "approve"}
        else:
            return {"action": "edit_and_approve", "report": edited_report}
    return None


def show_ai_workflow(patient_id):
    session_key = f"ai_workflow_thread_{patient_id}"
    thread_id = st.session_state.get(session_key)
    inputs = None
    if thread_id is None:
        with st.container(key="workflow_setup"):
            st.subheader("Workflow setup")
            start = workflow_input(patient_id)
        if start is None:
            return
        thread_id, inputs = start
        st.session_state[session_key] = thread_id

    config = {"configurable": {"thread_id": thread_id}}
    try:
        with open_workflow() as graph:
            snapshot = run_workflow(graph, config, inputs) if inputs else graph.get_state(config)
            state = snapshot.values
            if state and state.get("patient_id") != patient_id:
                st.error("The workflow state is unavailable for this patient.")
                return
            if not state:
                st.error("The workflow state is unavailable for this patient.")
            else:
                if "current_image_reference" in state:
                    selected = state.get("current_examination_id")
                    source = f"Examination #{selected}" if selected is not None else "Uploaded X-ray"
                    st.caption(f"Current X-ray · {source} · {state['current_examination_date']}")
                    st.caption(f"Mode · {MODES[state.get('mode', 'automatic')]}")
                show_workflow_steps(snapshot)
                if snapshot.interrupts:
                    request = snapshot.interrupts[0]
                    decision = review_workflow(state["draft_report"], thread_id, request)
                    if decision is not None:
                        run_workflow(graph, config, Command(resume={request.id: decision}))
                        st.rerun()
                    show_workflow_results(state)
                    return
                show_workflow_results(state)
                if snapshot.next:
                    st.caption(STAGES[snapshot.next[0]])
                    if st.button("Continue AI workflow", key=f"continue_{thread_id}"):
                        run_workflow(graph, config, None)
                        st.rerun()
                    return
    except (OSError, SQLiteError):
        st.error("Could not access the local workflow checkpoint or database. Try again.")
        return

    try:
        remove_upload(thread_id)
    except (OSError, ValueError):
        st.warning("Could not remove the temporary workflow upload.")
    if st.button("Start another workflow", key=f"new_{thread_id}"):
        del st.session_state[session_key]
        st.rerun()


def show_workflow_results(state):
    if state.get("error"):
        error = state["error"]
        st.error(f"{STAGES[error['stage']]}. {error['message']}")
    elif state.get("saved_examination_id") is not None:
        st.success(f"Approved report saved as examination #{state['saved_examination_id']}.")
    elif state.get("reviewed_examination_id") is not None:
        st.success(f"Comparison review saved for examination #{state['reviewed_examination_id']}.")
        with st.expander("Approved workflow report", expanded=True):
            st.text(state["physician_feedback"].get("report", state["draft_report"]))
    elif state.get("approval_status") == "rejected":
        st.info("Workflow draft rejected. No approved report was saved.")
    elif state.get("approval_status") == "pending":
        st.info("Stage · Awaiting physician review")

    if state.get("historical_context"):
        with st.expander("Workflow historical sources"):
            for source in state["historical_context"]:
                st.caption(f"Report #{source['report_id']} · {source['date']}")
                st.text(source["text"])
    if state.get("comparison_result"):
        with st.expander("Workflow comparison", expanded=True):
            prior = state["previous_image_report"]
            st.caption(f"Prior image · Examination #{prior['report_id']} · {prior['date']}")
            if state.get("approval_status") == "pending":
                try:
                    previous_image = read_xray(state["previous_image_reference"])
                    current_image = read_xray(state["current_image_reference"])
                    show_workflow_images(previous_image, current_image)
                except (OSError, ValueError):
                    st.info("One of the selected X-rays could not be previewed.")
            st.warning("Unverified draft — requires physician review.")
            st.text(state["comparison_result"])
    else:
        if state.get("comparison_note"):
            st.info(state["comparison_note"])
        if state.get("approval_status") == "pending":
            with st.expander("Current X-ray"):
                try:
                    st.image(read_xray(state["current_image_reference"]), width=480)
                except (OSError, ValueError):
                    st.info("The current X-ray could not be previewed.")


def main():
    st.set_page_config(page_title="CHARLES NICOLLE", page_icon=str(LOGO), layout="wide")
    st.html(ASSETS / "dashboard.css")
    init_db()
    patients = {patient["id"]: patient for patient in get_patients()}
    section, patient_id = show_sidebar(patients)
    with st.container(key="page_intro"):
        st.title(section, anchor=False)
        st.markdown(SECTIONS[section][1])

    if section == "Patients":
        show_patients(patient_id, patients)
    elif patient_id is None:
        st.info("Add a fictional patient before opening this section.")
        if st.button("Go to Patients", type="primary"):
            go_to("Patients")
    else:
        pages = {
            "AI Workflow": show_ai_workflow,
            "Patient History": show_history,
            "Ask AI (RAG)": show_report_search,
        }
        pages[section](patient_id)


main()
