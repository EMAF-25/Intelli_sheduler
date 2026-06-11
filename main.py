"""
Entry point for manual smoke-testing of Phase 1 models.
Run:  python main.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from models.task import Task, TaskType, all_task_types
from models.datacenter import Datacenter

console = Console()


def demo_task_catalog():
    console.print(Panel("[bold cyan]TASK CATALOG[/bold cyan]"))
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Task Type", style="cyan")
    table.add_column("CPU Demand")
    table.add_column("RAM (GB)")
    table.add_column("Base Runtime (s)")
    table.add_column("Deadline (s)")

    for name in all_task_types():
        t = Task(task_type=TaskType(name))
        p = t.profile
        table.add_row(
            name,
            f"{p['cpu_demand']:.0%}",
            str(p['ram_demand_gb']),
            str(p['base_runtime_s']),
            str(p['deadline_s']),
        )
    console.print(table)


def demo_datacenter():
    console.print(Panel("[bold cyan]DATACENTER STATE[/bold cyan]"))
    dc = Datacenter.default()

    table = Table(show_header=True, header_style="bold green")
    table.add_column("VM ID", style="green")
    table.add_column("vCPU")
    table.add_column("RAM (GB)")
    table.add_column("Idle Power (W)")
    table.add_column("Max Power (W)")
    table.add_column("CPU Util")
    table.add_column("RAM Util")
    table.add_column("Queue")

    for vm in dc.all_vms():
        s = vm.get_state()
        table.add_row(
            vm.vm_id,
            str(vm.vcpu),
            str(vm.ram_gb),
            str(vm.power_idle_w),
            str(vm.power_max_w),
            f"{s.cpu_utilization:.1%}",
            f"{s.ram_utilization:.1%}",
            str(s.queue_length),
        )

    console.print(table)
    console.print(f"\nDatacenter: {dc}")

    # Simulate a task assignment
    console.print("\n[yellow]Simulating task start on VM2...[/yellow]")
    vm2 = dc.get_vm("VM2")
    vm2.start_task("demo-task-1", cpu_demand_fraction=0.5, ram_demand_gb=3.0)
    dc.step_energy(delta_time_s=10.0)

    console.print(f"VM2 after 10s step: CPU={vm2.cpu_utilization:.1%}  "
                  f"RAM={vm2.ram_utilization:.1%}  "
                  f"Energy={vm2.energy_consumed_j:.1f}J  "
                  f"Power={vm2.current_power_w:.1f}W")


if __name__ == "__main__":
    console.rule("[bold]Phase 1 Smoke Test[/bold]")
    demo_task_catalog()
    demo_datacenter()
    console.rule("[bold green]Phase 1 OK[/bold green]")
