"""Page 2 — Live Simulation."""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from task_catalog.catalog import TaskCatalog
from config.settings import VM_CONFIGS, SLA_MAX_EXECUTION_TIME


# ---------------------------------------------------------------------------
# Pure helper computations (no Streamlit calls)
# ---------------------------------------------------------------------------

def _speedup(vcpu: int, cpu_demand: float) -> float:
    """Compute PPO physics-model speedup for a fresh (idle) VM."""
    reference_vcpu = 4.0
    demanded = cpu_demand * reference_vcpu
    s = vcpu / max(demanded, 0.1)
    return max(0.5, min(s, 2.0))


def _vm_estimate(base_s: float, vcpu: int, ram_gb: float,
                 ram_need: float, cpu_demand: float, deadline: float):
    """
    Return (est_seconds, meets_sla) for a VM/task pair.
    Returns (None, False) when the VM cannot physically hold the task's RAM.
    """
    if ram_need > ram_gb:
        return None, False
    est = round(base_s / _speedup(vcpu, cpu_demand), 1)
    return est, est <= deadline


def _backlog_color(cpu_frac: float) -> str:
    """Gauge bar colour based on CPU fraction."""
    if cpu_frac <= 0.5:
        return "#4CAF50"
    elif cpu_frac <= 0.85:
        return "#FF9800"
    return "#F44336"


def _vm_status_badge(backlog_s: float) -> str:
    if backlog_s < 0.1:
        return ":green[IDLE]"
    elif backlog_s < 15:
        return ":orange[BUSY]"
    return ":red[OVERLOADED]"


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.markdown("# :material/bolt: Live Simulation")
    st.markdown(
        "Select a task and watch the PPO scheduler allocate it in real-time. "
        "If the target VM is busy the task is **queued** — the VM earns a reward "
        "for on-time completion and incurs a penalty for missing its deadline or "
        "letting the queue grow too deep. "
        "If a VM lacks sufficient RAM the task is **auto-rerouted** at no penalty."
    )

    # ------------------------------------------------------------------ #
    # Session-state initialisation                                         #
    # ------------------------------------------------------------------ #
    if "live_dc" not in st.session_state:
        from config.datacenter_factory import build_datacenter
        from prediction.regression_predictor import RegressionPredictor
        from rl.ppo_agent import PPOAgent
        from scheduler.intelligent_scheduler import IntelligentScheduler
        from simulation.environment import CloudEnvironment

        dc        = build_datacenter()
        predictor = RegressionPredictor()
        predictor.load()
        agent     = PPOAgent()
        model_ok  = agent.load()
        env       = CloudEnvironment(dc)

        st.session_state.live_model_loaded = model_ok
        st.session_state.live_dc           = dc
        st.session_state.live_env          = env
        st.session_state.live_sched        = IntelligentScheduler(dc, None, predictor, agent)
        st.session_state.live_log          = []
        st.session_state.task_id_names     = {}   # task_id -> display name
        st.session_state.vm_stats          = {
            cfg["vm_id"]: {
                "cpu": 0.0, "ram": 0.0, "tasks": 0,
                "energy": 0.0, "ontime": 0, "late": 0, "rerouted": 0,
            }
            for cfg in VM_CONFIGS
        }

    if not st.session_state.get("live_model_loaded", False):
        st.warning(
            "No trained PPO model found — scheduling uses an untrained policy. "
            "Go to **Training Monitor** and start training first."
        )

    dc    = st.session_state.live_dc
    env   = st.session_state.live_env
    sched = st.session_state.live_sched

    # ------------------------------------------------------------------ #
    # Allocated-time reference table (collapsed by default)               #
    # ------------------------------------------------------------------ #
    with st.expander("Allocated Time Reference — SLA Deadlines & VM Estimates"):
        from models.task import get_task_profile, TaskType
        ref_rows = []
        for tt in TaskType:
            p  = get_task_profile(tt)
            dl = p["deadline_s"]
            row = {
                "Task Type": tt.value,
                "Deadline":  f"{dl:.1f}s",
                "Ideal VM":  f"VM{p['ideal_vm_tier'] + 1}",
            }
            for cfg in VM_CONFIGS:
                est, ok = _vm_estimate(
                    p["base_runtime_s"], cfg["vcpu"], cfg["ram_gb"],
                    p["ram_demand_gb"],  p["cpu_demand"], dl,
                )
                if est is None:
                    row[cfg["vm_id"]] = "N/A (RAM)"
                else:
                    row[cfg["vm_id"]] = f"{est}s  {'OK' if ok else 'LATE'}"
            ref_rows.append(row)
        st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Estimates assume an idle VM. "
            "N/A (RAM) = VM lacks RAM — task is auto-rerouted to the least-loaded "
            "capable VM at no penalty. "
            "LATE = task will breach its SLA on this VM and incur a penalty."
        )

    # ------------------------------------------------------------------ #
    # Task selector + schedule button                                      #
    # ------------------------------------------------------------------ #
    cat        = TaskCatalog()
    task_names = [row["Task Type"] for row in cat.as_list()]

    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        chosen = st.selectbox("Select Task", task_names)
    with c2:
        schedule_btn = st.button("Schedule Task", use_container_width=True, type="primary")

    if schedule_btn:
        from scheduler.intelligent_scheduler import build_state

        task = cat.create_task(chosen, submit_time=env.sim_time, noise=True)

        sched.monitor.snapshot(env.sim_time)
        state        = build_state(task, sched.monitor, sched.predictor)
        action_idx, _, _ = sched.agent.select_action(state)

        vm_ids     = [c["vm_id"] for c in VM_CONFIGS]
        chosen_vm  = vm_ids[action_idx]

        reward, info = env.step(task, chosen_vm)

        actual_vm = info["vm_id"]
        wait_s    = info["wait_time"]
        queued    = wait_s > 0.05
        rerouted  = info.get("rerouted", False)

        # Remember task name for queue display
        st.session_state.task_id_names[task.task_id] = chosen

        # Update per-VM stats
        s = st.session_state.vm_stats[actual_vm]
        s["cpu"]     = info["cpu_util"]
        s["ram"]     = info["ram_util"]
        s["tasks"]  += 1
        s["energy"] += info["energy"]
        if rerouted:
            s["rerouted"] += 1
        if info["sla_violated"]:
            s["late"]   += 1
        else:
            s["ontime"] += 1

        # Build status banner
        msg_parts = [f"**{chosen}** assigned to **{actual_vm}**"]
        if rerouted:
            msg_parts.append(f"*(auto-rerouted from {chosen_vm} — no penalty)*")
        if queued:
            msg_parts.append(f"queued — wait **{wait_s:.1f}s** before execution")
        msg_parts.append(f"Exec: **{info['exec_time']:.2f}s** / deadline: **{task.deadline_s:.1f}s**")
        msg_parts.append(f"CPU: {info['cpu_util']:.1%}  RAM: {info['ram_util']:.1%}")
        msg_parts.append("SLA OK" if not info["sla_violated"] else "**SLA VIOLATED — penalty applied**")
        msg_parts.append(f"Reward: **{reward:+.3f}**")

        if info["sla_violated"]:
            st.error(" | ".join(msg_parts))
        else:
            st.success(" | ".join(msg_parts))

        # Append to scheduling log
        st.session_state.live_log.append({
            "Task":        chosen,
            "Assigned VM": actual_vm,
            "Rerouted":    rerouted,
            "Wait (s)":    round(wait_s, 2),
            "Queued":      queued,
            "Exec (s)":    round(info["exec_time"], 2),
            "Deadline (s)":round(task.deadline_s, 1),
            "CPU %":       f"{info['cpu_util']:.1%}",
            "RAM %":       f"{info['ram_util']:.1%}",
            "SLA":         "OK" if not info["sla_violated"] else "VIOLATED",
            "Reward":      round(reward, 3),
        })

    # ------------------------------------------------------------------ #
    # VM States + Queue panels                                             #
    # ------------------------------------------------------------------ #
    st.subheader("VM States & Task Queues")
    vm_stats = st.session_state.vm_stats
    id_names = st.session_state.get("task_id_names", {})
    sim_t    = env.sim_time

    for cfg in VM_CONFIGS:
        vm = dc.get_vm(cfg["vm_id"])
        if not vm:
            continue
        s       = vm_stats[cfg["vm_id"]]
        backlog = vm.backlog_s
        q_raw   = list(vm._task_queue)
        n_q     = len(q_raw)

        with st.container(border=True):
            # ---- Row 1: VM name + all key stats inline ----
            h0, h1, h2, h3, h4, h5 = st.columns([2.2, 1, 1, 1, 1, 1])
            with h0:
                st.markdown(f"**{vm.vm_id}** &nbsp; {_vm_status_badge(backlog)}")
                st.caption(f"{vm.vcpu} vCPU / {vm.ram_gb} GB RAM")
            h1.metric("Backlog",  f"{backlog:.1f}s",
                      help="Seconds of work ahead in queue")
            h2.metric("Queued",   n_q,
                      help="Tasks currently waiting to run")
            h3.metric("Done",     s["tasks"])
            h4.metric("On-Time",  s["ontime"])
            h5.metric("Late",     s["late"])

            # ---- Row 2: CPU gauge + queue table ----
            g_col, q_col = st.columns([1, 2])

            with g_col:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=s["cpu"] * 100,
                    title={"text": "Last CPU %"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": _backlog_color(s["cpu"])},
                        "steps": [
                            {"range": [0, 50],  "color": "#E8F5E9"},
                            {"range": [50, 85], "color": "#FFF9C4"},
                            {"range": [85, 100],"color": "#FFCCBC"},
                        ],
                    },
                    number={"suffix": "%"},
                ))
                fig.update_layout(height=160, margin=dict(l=5, r=5, t=28, b=0),
                                  paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True, key=f"gauge_{cfg['vm_id']}")
                extra = f"  ·  Rerouted in: {s['rerouted']}" if s["rerouted"] else ""
                st.caption(
                    f"RAM {s['ram']:.1%}  ·  Energy {s['energy'] / 1000:.2f} kJ{extra}"
                )

            with q_col:
                label = (f"**Queued Tasks — {n_q} task{'s' if n_q != 1 else ''}**"
                         if n_q > 0 else "**Queued Tasks**")
                st.markdown(label)
                if q_raw:
                    q_rows = []
                    for entry in q_raw:
                        t_name    = id_names.get(entry["task_id"], entry["task_id"][:8])
                        finish_in = max(0.0, entry["completes_at"] - sim_t)
                        dl_in     = entry["deadline_at"] - sim_t
                        will_miss = entry["completes_at"] > entry["deadline_at"]
                        overdue   = sim_t > entry["deadline_at"] and entry["completes_at"] > sim_t
                        status    = "OVERDUE" if overdue else ("AT RISK" if will_miss else "On Track")
                        q_rows.append({
                            "Task":      t_name,
                            "Finish in": f"{finish_in:.1f}s",
                            "Deadline":  f"{max(0.0, dl_in):.1f}s",
                            "Status":    status,
                        })
                    st.dataframe(
                        pd.DataFrame(q_rows),
                        use_container_width=True,
                        hide_index=True,
                        height=min(200, 40 + n_q * 36),
                    )
                else:
                    st.caption("No tasks in queue — VM is idle.")
                st.caption(
                    "On-time completion → **+2.0**  ·  "
                    "Late completion → **−2.0**  ·  "
                    "Queue depth > 5 → **−0.4**/task  ·  "
                    "RAM reroute → no penalty"
                )

    # ------------------------------------------------------------------ #
    # Scheduling log                                                       #
    # ------------------------------------------------------------------ #
    if st.session_state.live_log:
        st.subheader("Scheduling Log")
        df = pd.DataFrame(st.session_state.live_log)
        # Colour-code the SLA column
        st.dataframe(df, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Reset button                                                         #
    # ------------------------------------------------------------------ #
    st.divider()
    if st.button("Reset Datacenter"):
        for key in ["live_dc", "live_sched", "live_env"]:
            st.session_state.pop(key, None)
        st.session_state.live_log      = []
        st.session_state.task_id_names = {}
        st.rerun()
