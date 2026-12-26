"""Local Windows CPU viewer. Uses fresh simulation frames, not a prerecorded clip."""
import os
from pathlib import Path
from queue import Queue
from threading import Thread
import time
import tkinter as tk
from tkinter import ttk, simpledialog
import mujoco as mj
import numpy as np
from .clarification_f16 import (
    InstructionAssessment,
    STATUS_CLARIFY,
    STATUS_PASS,
    assess_instruction,
)
from .deepseek_plan import plan, plan_steps
from .nav_video import PHASES, TITLES
from .run_plan import (
    DEFAULT_GUI_RUNS_DIR,
    EXAMPLES_DIR,
    allocate_run_dir,
    execute_plan,
)
from .decision_panel import DecisionPanel
from .sim_nav import CASES, Cancelled, episode
from .sim_policy import Walker
from .sim_vision import arena, lighting, camera_image
from .skill_plan import PlanValidationError, SkillPlan, UnsupportedPlanError, load_skill_plan

MODE_PRESET = "preset"
MODE_COMPOSITE = "composite"
MODE_LABELS = ("预设任务（七预设）", "组合计划（F8）")
DEFAULT_CLARIFICATION_ENABLED = True

PHASE_LABELS = {
    **PHASES,
    "recovery_brake":"中断后验证停稳",
    "recovery_check":"复核新帧",
    "recovery_search":"有界原地重搜",
    "wait": "原地等待",
    "find_scan": "原地搜索",
    "find_hold": "确认目标",
}

OFFLINE_EXAMPLES = (
    ("红球→等2秒→绿球（5步）", EXAMPLES_DIR / "red_wait_green.json"),
    ("先绿后红（2步 approach）", EXAMPLES_DIR / "green_then_red.json"),
    ("仅找到红球（1步 find）", EXAMPLES_DIR / "find_red.json"),
    ("等待2秒→靠近绿球（2步）", EXAMPLES_DIR / "wait_then_green.json"),
    ("红球→绿球（配合失视场景验停车）", EXAMPLES_DIR / "red_then_green.json"),
)

STOP_REASON_ZH = {
    "search_budget":"重搜剩余时间或次数不足",
    "recovery_timeout":"恢复时间已用完",
    "recovery_budget":"恢复预算不足",
    "stale_observation":"观测已过期",
    "plan_completed": "全部步骤完成",
    "found_3_consecutive_frames": "连续 3 帧检出目标",
    "goal_zone_settled": "到达目标区并停稳 1 秒",
    "wait_completed": "原地等待完成",
    "find_timeout": "搜索目标超时（15 s 上限）",
    "approach_timeout": "靠近目标超时（40 s 上限）",
    "global_timeout": "达到全局仿真时间上限（120 s）",
    "target_lost": "目标永久丢失",
    "tool_budget_exhausted": "步骤工具预算耗尽",
    "collision": "发生碰撞",
    "fallen": "机身失稳",
    "cancelled": "用户取消",
}

SETTLE_REASON_ZH = {
    "settled_in_tail": "零指令收尾已确认连续停稳",
    "settle_timeout": "收尾超时，未确认物理停稳",
    "window_closed_unverified": "窗口关闭，物理停稳未验证",
    "unsafe_sim_state_unverified": "仿真状态异常，物理停稳未验证",
    "settle_disabled_unverified": "未启用收尾验证",
    "nonzero_command_during_tail": "收尾阶段出现非零指令",
    "unverified": "物理停稳未验证",
}


def _describe_reason_zh(reason: str) -> str:
    if not reason:
        return "未知原因"
    if reason in STOP_REASON_ZH:
        return STOP_REASON_ZH[reason]
    for key, label in STOP_REASON_ZH.items():
        if reason.endswith(key):
            return label
    return reason


def _describe_settle_zh(stop_evidence: dict | None) -> str:
    if not isinstance(stop_evidence, dict):
        return "停止证据缺失（未验证）"
    cmd_zero = bool(stop_evidence.get("command_zero"))
    settled = bool(stop_evidence.get("physical_settled"))
    reason = str(stop_evidence.get("settle_reason") or "unverified")
    reason_zh = SETTLE_REASON_ZH.get(reason, reason)
    if cmd_zero and settled:
        return "命令已归零，物理已停稳"
    if cmd_zero:
        return f"命令已归零，物理未停稳/未验证（{reason_zh}）"
    return f"命令未确认归零（{reason_zh}）"


def external(world, renderer):
    cam=mj.MjvCamera()
    cam.azimuth=122
    cam.elevation=-27
    xy=world.display.qpos[:2]
    target=world.display.mocap_pos[int(world.color=="green")]
    rel=target[:2]-xy if target[2]>0 else np.zeros(2)
    cam.lookat[:]=[*(xy+.32*rel),.1]
    cam.distance=max(.75,.45+np.linalg.norm(rel)*.95)
    return camera_image(renderer,world.display,cam,True)


class App:
    def __init__(
        self,
        *,
        frame_interval_s=0.1,
        results_root: Path | None = None,
        clarification_enabled: bool | None = None,
    ):
        root=self.root=tk.Tk()
        root.title("Microduck   /   视觉导航实验室")
        root.configure(bg="#0e1c2c")
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.running=self.quit=self.cancel=self.pause=False
        self.frame_interval_s=float(frame_interval_s)
        self.results_root=Path(results_root) if results_root is not None else DEFAULT_GUI_RUNS_DIR
        self._default_clarification_enabled = (
            DEFAULT_CLARIFICATION_ENABLED
            if clarification_enabled is None
            else bool(clarification_enabled)
        )
        self.key=""
        self.pending=False
        self.request_gen=0
        self.discarded_responses=0
        self.active_plan: SkillPlan | None = None
        self.plan_source=""
        self.plan_error=""
        self.clarification_question=""
        self.last_assessment: InstructionAssessment | None = None
        self.step_statuses: dict[int, str] = {}
        self.current_step_index: int | None = None
        self.last_report: dict | None = None
        self.last_run_dir: Path | None = None
        self._suppress_prompt_trace=False

        def label(text,size=12,ink="#e1f1fa",parent=root,justify="left"):
            return tk.Label(parent,text=text,font=("Microsoft YaHei",size),
                            fg=ink,bg="#0e1c2c",anchor="w",justify=justify)

        label("Microduck     /     CPU 视觉导航",18).grid(row=0,column=0,sticky="w",padx=18,pady=12)
        label("MuJoCo   ·   ONNX   ·   50 Hz",12,"#69dfcd").grid(row=0,column=1,sticky="w",padx=12)

        menu=tk.Frame(root,bg="#0e1c2c")
        menu.grid(row=1,columnspan=2,padx=16,sticky="w")
        self.mode_box=ttk.Combobox(menu,values=list(MODE_LABELS),state="readonly",width=17)
        self.mode_box.current(0)
        self.mode_box.bind("<<ComboboxSelected>>",self._on_mode_change)
        self.mode_box.pack(side="left",padx=4)

        self.scene_label=label("任务：",10,"#a7bdcc",parent=menu)
        self.scene_label.pack(side="left",padx=(6,0))
        self.case=ttk.Combobox(menu,values=[TITLES[c] for c in CASES],state="readonly",width=21)
        self.lag=ttk.Combobox(menu,values=[f"额外延迟 {i} ms" for i in (0,15,20,25,30)],
                              state="readonly",width=15)
        self.shift=ttk.Combobox(menu,values=["原始布局","目标偏移 +6 cm"],state="readonly",width=15)
        for selector in [self.case,self.lag,self.shift]:
            selector.current(0)
            selector.pack(side="left",padx=4)
        self.case.bind("<<ComboboxSelected>>",self._on_scene_change)
        self.lag.bind("<<ComboboxSelected>>",self._on_scene_change)
        self.shift.bind("<<ComboboxSelected>>",self._on_scene_change)

        self.start=ttk.Button(menu,text="开始仿真",command=self.play)
        self.freeze=ttk.Button(menu,text="暂停",command=self.toggle)
        self.stop_btn=ttk.Button(menu,text="结束本轮",command=self.stop)
        for button in [self.start,self.freeze,self.stop_btn]:
            button.pack(side="left",padx=4)

        label("外部视角   /   仅展示").grid(row=2,column=0,sticky="w",padx=16,pady=8)
        label("头部相机   /   RGB 10 Hz").grid(row=2,column=1,sticky="w",padx=12)
        self.views=[]
        for i,(width,height) in enumerate([(576,360),(384,216)]):
            panel=tk.Canvas(root,width=width,height=height,bg="#193045",highlightthickness=0)
            panel.grid(row=3,column=i,padx=12,sticky="n")
            self.views.append(panel)

        self.panel=DecisionPanel(root)
        self.status=label("请选择任务，再点击开始仿真。右侧为算法实际使用的画面。",12,"#69dfcd")
        self.status.config(wraplength=980)
        self.status.grid(row=4,columnspan=2,sticky="w",padx=16,pady=(12,6))

        offline_bar=tk.Frame(root,bg="#0e1c2c")
        offline_bar.grid(row=5,columnspan=2,padx=16,pady=(0,6),sticky="w")
        label("组合离线示例：",10,"#a7bdcc",parent=offline_bar).pack(side="left",padx=(4,2))
        self.example_box=ttk.Combobox(
            offline_bar,
            values=[name for name,_ in OFFLINE_EXAMPLES],
            state="disabled",
            width=32,
        )
        self.example_box.current(0)
        self.example_box.pack(side="left",padx=4)
        self.load_example_btn=ttk.Button(
            offline_bar,
            text="载入离线示例（免密钥）",
            command=self.load_offline_example,
            state="disabled",
        )
        self.load_example_btn.pack(side="left",padx=4)
        self.enhanced = tk.BooleanVar(root, False)
        self.nav_toggle = ttk.Checkbutton(offline_bar, text="增强导航",
                                          variable=self.enhanced, state="disabled")
        self.nav_toggle.pack(side="left",padx=8)
        self.recovery_on=tk.BooleanVar(root,False)
        self.recovery_toggle=ttk.Checkbutton(offline_bar,text="中断恢复",variable=self.recovery_on,state="disabled")
        self.recovery_toggle.pack(side="left",padx=4)
        self.r9_on=tk.BooleanVar(root,False)
        self.r9_toggle=ttk.Checkbutton(offline_bar,text="R9 回扫与平滑",
                                      variable=self.r9_on,state="disabled")
        self.r9_toggle.pack(side="left",padx=4)
        self.r10_on=tk.BooleanVar(root,False)
        self.r10_toggle=ttk.Checkbutton(offline_bar,text="R10.1 扩展回扫",
                variable=self.r10_on,state="disabled")
        self.r10_toggle.pack(side="left",padx=4)
        self.clarification_on=tk.BooleanVar(root,self._default_clarification_enabled)
        self.clarification_toggle=ttk.Checkbutton(
            offline_bar,
            text="指令消歧",
            variable=self.clarification_on,
            state="disabled",
        )
        self.clarification_toggle.pack(side="left",padx=4)

        bar=tk.Frame(root,bg="#0e1c2c")
        bar.grid(row=6,columnspan=2,padx=16,pady=(0,6),sticky="w")
        self.prompt_var=tk.StringVar(value="先去绿球旁边，再找到红球并停下")
        self.prompt_var.trace_add("write",self._on_prompt_change)
        self.prompt=ttk.Entry(bar,width=52,textvariable=self.prompt_var)
        self.prompt.pack(side="left",padx=4)
        self.ask=ttk.Button(bar,text="DeepSeek 解析（联网）",command=self.request_plan)
        self.ask.pack(side="left",padx=4)
        self.clear=ttk.Button(bar,text="清除临时密钥",command=self.clear_key)
        self.clear.pack(side="left",padx=4)

        self.plan_view=tk.Label(
            root,
            text="",
            font=("Microsoft YaHei",10),
            fg="#e1f1fa",
            bg="#15283b",
            anchor="nw",
            justify="left",
            padx=12,
            pady=8,
            wraplength=980,
        )
        self.plan_view.grid(row=7,columnspan=2,sticky="we",padx=16,pady=(4,8))

        label(
            "点击联网按钮后仅发一次文字请求，不上传图像，不会自动开始仿真。组合模式每轮结果自动保存到独立目录，不保存密钥与请求内容。",
            10,
            "#a7bdcc",
        ).grid(row=8,columnspan=2,sticky="w",padx=18,pady=(0,12))

        self._refresh_plan_view()

    def _store_report(self, report: dict) -> None:
        self.last_report = report
        if not self.quit:
            self.panel.finish(report)

    def current_mode(self) -> str:
        return MODE_COMPOSITE if self.mode_box.current()==1 else MODE_PRESET

    def set_mode(self, mode: str) -> None:
        if self.running:
            return
        idx = 1 if mode == MODE_COMPOSITE else 0
        if self.mode_box.current() != idx:
            self.mode_box.current(idx)
            self._on_mode_change()

    def _selected_scene_text(self) -> str:
        idx = self.case.current()
        scene_name = TITLES[CASES[idx]] if 0 <= idx < len(CASES) else "未选择"
        return f"{scene_name} · {self.lag.get()} · {self.shift.get()}"

    def _invalidate_plan(
        self,
        notice: str = "",
        *,
        clear_pending: bool = True,
        clarification_question: str = "",
    ) -> None:
        self.request_gen += 1
        self.active_plan = None
        self.plan_source = ""
        self.step_statuses = {}
        self.current_step_index = None
        self.clarification_question = clarification_question
        if clear_pending and self.pending:
            self.pending = False
        if notice:
            self.plan_error = notice
        if not self.running and not self.pending:
            self._set_idle_widget_states()
        self._refresh_plan_view()

    def _set_idle_widget_states(self) -> None:
        in_comp = self.current_mode() == MODE_COMPOSITE
        can_start = (not in_comp) or (self.active_plan is not None and not self.pending)
        self.mode_box.config(state="readonly")
        self.case.config(state="readonly")
        self.lag.config(state="readonly")
        self.shift.config(state="readonly")
        self.prompt.config(state="normal")
        self.ask.config(state="normal")
        self.clear.config(state="normal")
        self.start.config(state="normal" if can_start else "disabled")
        self.example_box.config(state="readonly" if in_comp else "disabled")
        self.load_example_btn.config(state="normal" if in_comp else "disabled")
        self.recovery_toggle.config(state="normal" if in_comp else "disabled")
        self.r9_toggle.config(state="normal" if in_comp else "disabled")
        self.r10_toggle.config(state="normal" if in_comp else "disabled")
        self.nav_toggle.config(state="normal" if in_comp else "disabled")
        self.clarification_toggle.config(state="normal" if in_comp else "disabled")

    def _set_running_widget_states(self) -> None:
        for widget in (
            self.mode_box,
            self.case,
            self.lag,
            self.shift,
            self.example_box,
            self.nav_toggle,
            self.recovery_toggle,
            self.r9_toggle,
            self.r10_toggle,
            self.clarification_toggle,
            self.load_example_btn,
            self.prompt,
            self.ask,
            self.start,
            self.clear,
        ):
            widget.config(state="disabled")

    def _on_mode_change(self, _event=None) -> None:
        if self.running:
            return
        in_comp = self.current_mode() == MODE_COMPOSITE
        self.plan_error = ""
        self.clarification_question = ""
        self.last_assessment = None
        self.enhanced.set(False)
        self.recovery_on.set(False)
        self.r9_on.set(False)
        self.r10_on.set(False)
        self.clarification_on.set(self._default_clarification_enabled)
        self._invalidate_plan(clear_pending=True)
        if in_comp:
            self.scene_label.config(text="场景：")
            self.ask.config(text="DeepSeek 生成计划（联网）")
            if self.case.current() < 0:
                self.case.current(0)
            self._suppress_prompt_trace = True
            try:
                self.prompt_var.set("先找到红球，去红球旁边，等2秒，再找到绿球并去绿球旁边")
            finally:
                self._suppress_prompt_trace = False
            self.status.config(
                text="已切换至组合计划模式：请载入离线示例（免密钥）或点击联网生成计划。"
            )
        else:
            self.scene_label.config(text="任务：")
            self.ask.config(text="DeepSeek 解析（联网）")
            if self.case.current() < 0:
                self.case.current(0)
            self.status.config(text="已切换至预设任务模式：请选择任务，再点击开始仿真。")
        self._set_idle_widget_states()
        self._refresh_plan_view()

    def _on_scene_change(self, _event=None) -> None:
        self._refresh_plan_view()

    def _on_prompt_change(self, *_args) -> None:
        if self._suppress_prompt_trace or self.running:
            return
        if self.current_mode() == MODE_COMPOSITE:
            had_plan = self.active_plan is not None or self.pending
            had_clarify = bool(self.clarification_question)
            self.last_assessment = None
            if not had_plan and had_clarify:
                self.plan_error = ""
            self._invalidate_plan(
                "指令已修改，旧计划已失效，请重新生成计划或载入离线示例。"
                if had_plan
                else "",
                clear_pending=True,
                clarification_question="",
            )
            if had_plan:
                self.status.config(text="指令已修改，旧计划已失效。")
            elif had_clarify:
                self.status.config(text="指令已修改，请点击「DeepSeek 生成计划（联网）」重新解析。")
        elif self.pending:
            self.request_gen += 1
            self.pending = False
            self._set_idle_widget_states()
            self.status.config(text="指令已修改，已取消等待旧解析响应。")

    def _refresh_plan_view(self) -> None:
        if self.current_mode() == MODE_PRESET:
            idx = self.case.current()
            title = TITLES[CASES[idx]] if 0 <= idx < len(CASES) else "未选择"
            self.plan_view.config(
                text=(
                    f"模式：预设任务（旧）   |   当前任务：{title}   |   "
                    f"参数：{self.lag.get()} · {self.shift.get()}"
                )
            )
            return

        scene_info = self._selected_scene_text()
        if self.active_plan is None:
            if self.clarification_question:
                self.plan_view.config(
                    text=(
                        f"模式：组合计划（F8）   |   当前场景：{scene_info}\n"
                        f"当前计划：无（前置检查已拦截，执行已禁用）\n"
                        f"追问/提示：{self.clarification_question}"
                    )
                )
                return
            hint = self.plan_error or "尚未加载计划。请点击「载入离线示例（免密钥）」或「DeepSeek 生成计划（联网）」。"
            self.plan_view.config(
                text=f"模式：组合计划（F8）   |   当前场景：{scene_info}\n当前计划：无\n提示：{hint}"
            )
            return

        lines = [
            f"模式：组合计划（F8）   |   来源：{self.plan_source}   |   场景：{scene_info}   |   失败策略：立即停车"
        ]
        status_tags = {
            "running": "[执行中] ",
            "succeeded": "[已完成] ",
            "failed": "[失败] ",
            "cancelled": "[已取消] ",
            "skipped": "[已跳过] ",
        }
        for i, step in enumerate(self.active_plan.steps, 1):
            tag = status_tags.get(self.step_statuses.get(i, ""), "[待执行] ")
            lines.append(f"  {tag}{i}. {step.describe_zh()}")
        if self.plan_error:
            lines.append(f"状态/原因：{self.plan_error}")
        if self.last_run_dir is not None:
            lines.append(f"最近结果目录：{self.last_run_dir}")
        self.plan_view.config(text="\n".join(lines))

    def load_offline_example(self, index: int | None = None) -> SkillPlan | None:
        if self.running:
            return None
        if self.current_mode() != MODE_COMPOSITE:
            self.set_mode(MODE_COMPOSITE)
        idx = self.example_box.current() if index is None else index
        if not (0 <= idx < len(OFFLINE_EXAMPLES)):
            self.status.config(text="请选择有效的离线示例。")
            return None
        self.example_box.current(idx)
        title, path = OFFLINE_EXAMPLES[idx]
        self.request_gen += 1
        if self.pending:
            self.pending = False
        try:
            loaded = load_skill_plan(path)
        except (PlanValidationError, OSError) as exc:
            self.active_plan = None
            self.plan_source = ""
            self.plan_error = str(exc)
            self._set_idle_widget_states()
            self._refresh_plan_view()
            self.status.config(text=f"离线示例加载失败：{exc}")
            return None
        self.active_plan = loaded
        self.plan_source = f"离线示例：{title}"
        self.plan_error = ""
        self.clarification_question = ""
        self.last_assessment = None
        self.step_statuses = {}
        self.current_step_index = None
        self._set_idle_widget_states()
        self._refresh_plan_view()
        self.status.config(
            text=f"已载入离线示例「{title}」（{len(loaded.steps)} 步，无需密钥），核对后点击开始仿真。"
        )
        return loaded

    def clear_key(self):
        if self.running:
            return
        self.key=""
        self.status.config(text="临时密钥已清除，不修改系统环境变量。")

    def request_plan(self):
        if self.pending or self.running:
            return
        mode = self.current_mode()
        raw_instruction = self.prompt_var.get()
        instruction = raw_instruction.strip()
        if mode == MODE_COMPOSITE and self.clarification_on.get():
            assessment = assess_instruction(raw_instruction)
            self.last_assessment = assessment
            if assessment.status != STATUS_PASS:
                prefix = "需要澄清" if assessment.status == STATUS_CLARIFY else "指令已拦截"
                msg = f"【{prefix}】{assessment.question} 请改写指令后重新解析。"
                self._invalidate_plan(
                    msg,
                    clear_pending=True,
                    clarification_question=msg,
                )
                self.status.config(text=msg)
                return
        else:
            self.last_assessment = None
        if not instruction or len(instruction)>300 or "sk-" in instruction.lower():
            if mode == MODE_COMPOSITE:
                self._invalidate_plan("请输入 1 至 300 字的任务指令，不要填写密钥。", clear_pending=False)
            self.status.config(text="请输入 1 至 300 字的任务指令，不要填写密钥。")
            return
        key=self.key or os.getenv("DEEPSEEK_API_KEY","").strip()
        if not key:
            key=(simpledialog.askstring("DeepSeek","输入 API Key，仅在本次窗口内使用",
                                        show="*",parent=self.root) or "").strip()
            if not key:
                return
            self.key=key

        self.request_gen += 1
        gen = self.request_gen
        self.pending = True
        self.active_plan = None
        self.plan_source = ""
        self.plan_error = ""
        self.clarification_question = ""
        self.step_statuses = {}
        self.current_step_index = None
        if mode == MODE_PRESET:
            self.case.set("")
            self.case.config(state="disabled")
        self.ask.config(state="disabled")
        self.start.config(state="disabled")
        self.clear.config(state="disabled")
        self.status.config(text="正在请求 DeepSeek，仿真尚未开始…")
        self._refresh_plan_view()

        queue: Queue = Queue()

        def worker():
            try:
                if mode == MODE_COMPOSITE:
                    queue.put(("ok", plan_steps(instruction, key)))
                else:
                    queue.put(("ok", plan(instruction, key)))
            except (UnsupportedPlanError, PlanValidationError, ValueError) as exc:
                queue.put(("err", str(exc)))
            except Exception:
                queue.put(("err", "解析失败，没有执行任务。"))

        def check():
            if self.quit:
                return
            if gen != self.request_gen:
                if not queue.empty():
                    queue.get()
                    self.discarded_responses += 1
                else:
                    self.root.after(40, check)
                return
            if queue.empty():
                self.root.after(40, check)
                return
            kind, reply = queue.get()
            if gen != self.request_gen:
                self.discarded_responses += 1
                return
            self.pending = False
            if kind != "ok":
                if "401" in reply or "密钥" in reply:
                    self.key = ""
                self.active_plan = None
                self.plan_source = ""
                self.plan_error = reply
                self._set_idle_widget_states()
                self.status.config(text=reply)
                self._refresh_plan_view()
                return
            if mode == MODE_COMPOSITE:
                skill_plan, seconds, tokens = reply
                self.active_plan = skill_plan
                self.plan_source = f"DeepSeek 生成（{seconds} s · {tokens or '未知'} tokens）"
                self.plan_error = ""
                self.clarification_question = ""
                self.step_statuses = {}
                self._set_idle_widget_states()
                self.status.config(
                    text=(
                        f"已生成 {len(skill_plan.steps)} 步组合计划（{seconds} s · "
                        f"{tokens or '未知'} tokens），核对预览后点击开始仿真。"
                    )
                )
                self._refresh_plan_view()
            else:
                task, seconds, tokens = reply
                self.case.current(CASES.index(task))
                self._set_idle_widget_states()
                self.status.config(
                    text=f"已匹配「{TITLES[task]}」  {seconds} s  ·  {tokens or '未知'} tokens    核对后点击开始仿真"
                )
                self._refresh_plan_view()

        Thread(target=worker, daemon=True).start()
        self.root.after(40, check)

    def _on_step_change(self, step_index: int, total: int, step, status: str) -> None:
        self.current_step_index = step_index
        self.step_statuses[step_index] = status
        if status == "running":
            self.plan_error = ""
        self._refresh_plan_view()
        self.root.update_idletasks()

    def close(self):
        self.quit=True
        self.stop()
        if not self.running:
            self.root.destroy()

    def stop(self):
        self.cancel=True

    def toggle(self):
        if self.running:
            self.pause=not self.pause
            self.freeze.configure(text="继续" if self.pause else "暂停")

    def preview(self,world,rgb,obs):
        for view,pixels in zip(self.views,(external(world,self.camera),rgb)):
            h,w=pixels.shape[:2]
            img=tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode()+pixels.tobytes(),format="PPM")
            if w==256:
                img=img.zoom(3).subsample(2)
            view.delete("all")
            view.create_image(0,0,anchor="nw",image=img)
            view.image=img
        phase_zh = PHASE_LABELS.get(world.phase, world.phase)
        self.panel.draw(world,obs,phase_zh)
        if self.current_mode() == MODE_COMPOSITE and world.step_index is not None:
            target_info = (
                "原地等待"
                if world.phase == "wait"
                else (
                    ("红球" if world.color == "red" else "绿球")
                    + (" · 已检出" if obs.visible else " · 未检出")
                )
            )
            self.status.config(
                text=(
                    f"{world.tick/50:05.2f} s   |   步骤 {world.step_index}/{world.step_total}："
                    f"{world.step_desc}   |   {phase_zh}   |   {target_info}"
                )
            )
        else:
            color="红球" if world.color=="red" else "绿球"
            self.status.config(
                text=f"{world.tick/50:05.2f} s     {phase_zh}     {color}     "
                + ("已检出" if obs.visible else "未检出")
            )
        self.next_frame += self.frame_interval_s
        while True:
            self.root.update()
            if self.cancel:
                raise Cancelled()
            now=time.monotonic()
            if self.pause:
                self.next_frame=now
            elif now>=self.next_frame:
                self.next_frame=now
                return
            time.sleep(.01)

    def play(self):
        if self.running or self.pending:
            return
        mode = self.current_mode()
        if self.case.current()<0:
            self.status.config(text="请先选择场景或任务。")
            return
        if mode == MODE_COMPOSITE and self.active_plan is None:
            self.status.config(text="当前无有效组合计划，请先载入离线示例或联网生成。")
            return
        case=CASES[self.case.current()]
        lag=(0,3,4,5,6)[self.lag.current()]
        offset=self.shift.current()*.06
        plan_to_run = self.active_plan if mode == MODE_COMPOSITE else None
        run_dir = (
            allocate_run_dir(self.results_root, prefix=f"gui_{case}")
            if mode == MODE_COMPOSITE
            else None
        )
        self.panel.reset()
        self.running=True
        self.pause=self.cancel=False
        self.step_statuses = {}
        self.current_step_index = None
        self.plan_error = ""
        self.last_report = None
        if run_dir is not None:
            self.last_run_dir = run_dir
        self._set_running_widget_states()
        self._refresh_plan_view()
        self.status.config(text="正在加载预训练策略和仿真场景…")
        self.root.update_idletasks()
        try:
            w=Walker(lag=lag,decorate=arena)
            lighting(w.scene)
            with mj.Renderer(w.model,144,256) as eye, mj.Renderer(w.model,360,576) as self.camera:
                self.next_frame=time.monotonic()
                if mode == MODE_COMPOSITE:
                    r=execute_plan(
                        w,
                        eye,
                        plan_to_run,
                        case=case,
                        shift=offset,
                        out=run_dir,
                        recovery=self.recovery_on.get(),
                        switch_scan=self.r9_on.get() or self.r10_on.get(),
                        smooth_stop=self.r9_on.get() or self.r10_on.get(),
                        bearing_scan=self.r10_on.get(), adaptive_budget=self.r10_on.get(),
                        navigation="enhanced" if self.enhanced.get() else "baseline",
                        preview=self.preview,
                        can_settle=lambda: not self.quit,
                        on_step_change=self._on_step_change,
                        on_report=self._store_report,
                        reraise_cancel=True,
                    )
                    self.last_report = r
                    for rec in r["steps"]:
                        self.step_statuses[rec["step_index"]] = rec["status"]
                    s = r["summary"]
                    stop_zh = _describe_settle_zh(r.get("stop_evidence"))
                    if s["success"]:
                        self.plan_error = stop_zh
                        self.status.config(
                            text=(
                                f"组合计划完成：{s['completed_steps']}/{s['total_steps']} 步   "
                                f"任务 {s['task_elapsed_s']:.1f} s / 收尾 {s['settle_elapsed_s']:.1f} s   "
                                f"{stop_zh}   结果：{run_dir}"
                            )
                        )
                    else:
                        reason_zh = _describe_reason_zh(s["stop_reason"])
                        self.plan_error = (
                            f"第 {s['failed_step_index']} 步失败（{reason_zh}），"
                            f"{stop_zh}，跳过步骤 {s['skipped_steps']}"
                        )
                        self.status.config(
                            text=f"任务 {s['task_elapsed_s']:.1f} s   {self.plan_error}   结果：{run_dir}"
                        )
                else:
                    r=episode(w,eye,case,shift=offset,preview=self.preview)
                    self.last_report = r
                    result="目标丢失，已停稳" if r["safe_exit"] else "未完成"
                    if r["success"]:
                        result=f"已到达并停稳，距离 {r['judge']['final_distance_m']:.3f} m"
                    self.status.config(text=f"{r['elapsed']:.1f} s    {result}    工具调用 {r['calls']} 次")
        except Cancelled as exc:
            rep = getattr(exc, "report", None) or self.last_report
            if mode == MODE_COMPOSITE and rep is not None:
                self.last_report = rep
                for rec in rep["steps"]:
                    self.step_statuses[rec["step_index"]] = rec["status"]
                stop_zh = _describe_settle_zh(rep.get("stop_evidence"))
                self.plan_error = f"本轮已取消（{stop_zh}），跳过步骤 {rep['summary']['skipped_steps']}"
                if not self.quit:
                    self.status.config(text=f"本轮已取消   {stop_zh}   结果：{run_dir}")
            elif not self.quit:
                self.status.config(text="本轮已取消")
        except Exception as exc:
            self.plan_error = f"仿真错误：{exc}"
            if not self.quit:
                self.status.config(text=f"仿真错误  {exc}")
        finally:
            self.running=False
            if self.quit:
                self.root.destroy()
            else:
                self._set_idle_widget_states()
                self.freeze.config(text="暂停")
                self._refresh_plan_view()


if __name__=="__main__":
    App().root.mainloop()
