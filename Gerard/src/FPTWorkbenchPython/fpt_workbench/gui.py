"""PySide6 desktop interface for the FPT shape-engineering workbench."""

from __future__ import annotations

import logging
from threading import Event
from typing import Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .core import (
    OptimizationProgress,
    OptimizationResult,
    TargetDistribution,
    build_distribution_catalog,
    build_target,
    calc_fpt_pdf_m1,
    effective_potential,
    optimize_weights,
    probe_pool_envelope,
)
from .io import export_ordering_csv, import_weights_csv

LOGGER = logging.getLogger(__name__)


class OptimizationWorker(QThread):
    """Run the numerical optimizer off the GUI thread."""

    progress = Signal(object)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        weights: Sequence[float],
        target: TargetDistribution,
        *,
        stage1_iterations: int,
        stage2_iterations: int,
        draw_stride: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        self.target = target
        self.stage1_iterations = stage1_iterations
        self.stage2_iterations = stage2_iterations
        self.draw_stride = draw_stride
        self.seed = seed
        self.stop_event = Event()

    def run(self) -> None:
        try:
            result = optimize_weights(
                self.weights,
                self.target,
                stage1_iterations=self.stage1_iterations,
                stage2_iterations=self.stage2_iterations,
                draw_stride=self.draw_stride,
                seed=self.seed,
                progress_callback=self.progress.emit,
                stop_event=self.stop_event,
            )
        except Exception as error:
            LOGGER.exception("FPT optimization failed")
            self.failed.emit(str(error))
        else:
            self.completed.emit(result)


class FPTWorkbenchWindow(QMainWindow):
    """Interactive GUI wrapper around the importable numerical package."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("1D FPT Shape Engineering Workbench")
        self.resize(1600, 950)
        self.catalog = build_distribution_catalog()
        self.spec_by_name = {spec.name: spec for spec in self.catalog}
        self.pool = np.array([], dtype=np.float64)
        self.target: TargetDistribution | None = None
        self.result: OptimizationResult | None = None
        self.worker: OptimizationWorker | None = None
        self.imported_pool = False
        self.stage1_losses: list[tuple[int, float]] = []
        self.stage2_losses: list[tuple[int, float, float]] = []
        self._building_pool = False

        self._create_controls()
        self._create_plot_panel()
        self._compose_window()
        self._connect_controls()
        self._build_pool()
        self._select_distribution(0, autoscale=True)

    def _create_controls(self) -> None:
        self.n_sites = QSpinBox()
        self.n_sites.setRange(10, 100)
        self.n_sites.setValue(60)

        self.min_weight = QDoubleSpinBox()
        self.min_weight.setRange(0.005, 0.945)
        self.min_weight.setSingleStep(0.005)
        self.min_weight.setDecimals(3)
        self.min_weight.setValue(0.025)

        self.max_weight = QDoubleSpinBox()
        self.max_weight.setRange(0.055, 0.995)
        self.max_weight.setSingleStep(0.005)
        self.max_weight.setDecimals(3)
        self.max_weight.setValue(0.975)

        self.seed = QSpinBox()
        self.seed.setRange(1, 999)
        self.seed.setValue(42)

        self.import_button = QPushButton("Import weight pool (CSV)")
        self.resample_button = QPushButton("Resample pool")
        self.pool_info = QLabel("Pool envelope: —")
        self.pool_info.setWordWrap(True)

        self.distribution = QComboBox()
        self.distribution.addItems([spec.name for spec in self.catalog])
        self.parameter_widgets: list[QDoubleSpinBox] = []
        self.parameter_form = QFormLayout()
        self.autoscale_button = QPushButton("Auto-scale target")
        self.target_info = QLabel("Target: —")
        self.target_info.setWordWrap(True)
        self.reachability_info = QLabel("Reachability: —")
        self.reachability_info.setWordWrap(True)

        self.stage1_iterations = QSpinBox()
        self.stage1_iterations.setRange(0, 60_000)
        self.stage1_iterations.setSingleStep(2_000)
        self.stage1_iterations.setValue(20_000)
        self.stage2_iterations = QSpinBox()
        self.stage2_iterations.setRange(500, 20_000)
        self.stage2_iterations.setSingleStep(500)
        self.stage2_iterations.setValue(6_000)
        self.draw_stride = QSpinBox()
        self.draw_stride.setRange(10, 400)
        self.draw_stride.setSingleStep(10)
        self.draw_stride.setValue(60)
        self.show_cdf = QCheckBox("Show CDF")
        self.log_pdf = QCheckBox("Log scale for PDF")
        self.run_button = QPushButton("Optimize")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.export_button = QPushButton("Export best ordering")
        self.export_button.setEnabled(False)
        self.status = QLabel("Status: Ready — adjust parameters and press Optimize")
        self.status.setWordWrap(True)

        self.control_layout = QVBoxLayout()
        self._add_group(
            "1. Lattice and disorder pool",
            [
                ("Sites N", self.n_sites),
                ("Minimum a", self.min_weight),
                ("Maximum b", self.max_weight),
                ("Seed", self.seed),
                ("", self.resample_button),
                ("", self.import_button),
                ("", self.pool_info),
            ],
        )
        target_group = QGroupBox("2. Log-concave target distribution")
        target_layout = QVBoxLayout(target_group)
        target_layout.addWidget(self.distribution)
        target_layout.addLayout(self.parameter_form)
        target_layout.addWidget(self.autoscale_button)
        target_layout.addWidget(self.target_info)
        target_layout.addWidget(self.reachability_info)
        self.control_layout.addWidget(target_group)
        self._add_group(
            "3. Two-stage simulated annealing",
            [
                ("Stage 1 iterations", self.stage1_iterations),
                ("Stage 2 iterations", self.stage2_iterations),
                ("Draw stride", self.draw_stride),
                ("", self.show_cdf),
                ("", self.log_pdf),
                ("", self.run_button),
                ("", self.stop_button),
                ("", self.export_button),
                ("", self.status),
            ],
        )
        self.control_layout.addStretch(1)

    def _add_group(self, title: str, rows: list[tuple[str, QWidget]]) -> None:
        group = QGroupBox(title)
        form = QFormLayout(group)
        for label, widget in rows:
            form.addRow(label, widget)
        self.control_layout.addWidget(group)

    def _create_plot_panel(self) -> None:
        self.figure = Figure(figsize=(11, 7), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax_pdf, self.ax_loss, self.ax_weights, self.ax_potential = (
            self.figure.subplots(2, 2).ravel()
        )

    def _compose_window(self) -> None:
        central = QWidget()
        layout = QHBoxLayout(central)
        controls = QWidget()
        controls.setLayout(self.control_layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(460)
        scroll.setWidget(controls)
        layout.addWidget(scroll)
        layout.addWidget(self.canvas, stretch=1)
        self.setCentralWidget(central)

    def _connect_controls(self) -> None:
        self.n_sites.valueChanged.connect(self._build_pool)
        self.min_weight.valueChanged.connect(self._build_pool)
        self.max_weight.valueChanged.connect(self._build_pool)
        self.seed.valueChanged.connect(self._seed_changed)
        self.resample_button.clicked.connect(self._resample)
        self.import_button.clicked.connect(self._import_weights)
        self.distribution.currentIndexChanged.connect(
            lambda index: self._select_distribution(index, autoscale=True)
        )
        self.autoscale_button.clicked.connect(self._autoscale_target)
        self.show_cdf.toggled.connect(self._refresh_plots)
        self.log_pdf.toggled.connect(self._refresh_plots)
        self.run_button.clicked.connect(self._start_optimization)
        self.stop_button.clicked.connect(self._stop_optimization)
        self.export_button.clicked.connect(self._export_result)

    def _build_pool(self, *_args: object) -> None:
        if self._building_pool:
            return
        self._building_pool = True
        try:
            self.imported_pool = False
            n = self.n_sites.value()
            low, high = self.min_weight.value(), self.max_weight.value()
            if high <= low + 0.01:
                high = min(0.995, low + 0.015)
                self.max_weight.setValue(high)
            rng = np.random.default_rng(self.seed.value())
            self.pool = rng.uniform(low, high, size=n)
            fast, cv_min, slow, slow_cv = probe_pool_envelope(
                self.pool, n_steps=5_000, seed=self.seed.value()
            )
            slow_text = f"{slow:.2e}" if np.isfinite(slow) else "∞"
            self.pool_info.setText(
                f"Envelope: fast μ={fast:.1f}, CV_min={cv_min:.3f}; "
                f"slow μ={slow_text}, CV={slow_cv:.3f}"
            )
            self._pool_envelope = (fast, cv_min, slow, slow_cv)
            self._refresh_ordering_plot(self.pool)
            self._build_target()
        finally:
            self._building_pool = False

    def _resample(self) -> None:
        self.imported_pool = False
        self.seed.setValue(self.seed.value() % 999 + 1)

    def _seed_changed(self, *_args: object) -> None:
        if not self.imported_pool:
            self._build_pool()

    def _import_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import weight pool", "", "CSV files (*.csv);;All files (*)"
        )
        if not path:
            return
        try:
            values = np.asarray(import_weights_csv(path), dtype=np.float64)
            if values.size < 2:
                raise ValueError("the imported weight pool must contain at least two values")
            self.pool = values
            self.imported_pool = True
            self.n_sites.blockSignals(True)
            self.n_sites.setRange(2, max(100, values.size))
            self.n_sites.setValue(values.size)
            self.n_sites.blockSignals(False)
            self._update_envelope_for_import()
            self._refresh_ordering_plot(values)
            self._build_target()
            self.status.setText(f"Imported {values.size} weights from {path}")
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Could not import weights", str(error))

    def _update_envelope_for_import(self) -> None:
        fast, cv_min, slow, slow_cv = probe_pool_envelope(
            self.pool, n_steps=5_000, seed=self.seed.value()
        )
        self._pool_envelope = (fast, cv_min, slow, slow_cv)
        slow_text = f"{slow:.2e}" if np.isfinite(slow) else "∞"
        self.pool_info.setText(
            f"Imported-pool envelope: fast μ={fast:.1f}, CV_min={cv_min:.3f}; "
            f"slow μ={slow_text}, CV={slow_cv:.3f}"
        )

    def _select_distribution(self, index: int, autoscale: bool) -> None:
        spec = self.catalog[index]
        while self.parameter_form.rowCount():
            self.parameter_form.removeRow(0)
        self.parameter_widgets.clear()
        for parameter in spec.parameters:
            label = QLabel(parameter.name)
            widget = QDoubleSpinBox()
            widget.setDecimals(4)
            widget.setRange(float(np.min(parameter.values)), float(np.max(parameter.values)))
            widget.setSingleStep(
                max(0.01, (float(np.max(parameter.values)) - float(np.min(parameter.values))) / 100)
            )
            widget.setValue(parameter.default)
            widget.setEnabled(parameter.active)
            self.parameter_form.addRow(label, widget)
            self.parameter_widgets.append(widget)
            widget.valueChanged.connect(self._build_target)
        if autoscale:
            self._autoscale_target()
        else:
            self._build_target()

    def _autoscale_target(self) -> None:
        spec = self.spec_by_name[self.distribution.currentText()]
        fast, cv_min, slow, _ = self._pool_envelope
        values = spec.autoscale(fast, cv_min, slow, self.pool.size)
        for widget, value in zip(self.parameter_widgets, values):
            widget.setValue(value)
        self._build_target()

    def _build_target(self, *_args: object) -> None:
        if not self.pool.size or not self.parameter_widgets:
            return
        spec = self.spec_by_name[self.distribution.currentText()]
        values = tuple(widget.value() for widget in self.parameter_widgets)
        try:
            self.target = build_target(spec.name, values, int(self.pool.size))
        except (ValueError, FloatingPointError) as error:
            self.target_info.setText(f"Target error: {error}")
            self.status.setText(f"Could not build target: {error}")
            return
        self.target_info.setText(
            f"Target: μ={self.target.mean:.1f} | σ={self.target.sigma:.1f} | "
            f"CV={self.target.cv:.3f} | T_max={self.target.pmf.size}"
        )
        fast, cv_min, slow, _ = self._pool_envelope
        messages = []
        if self.target.mean < fast * 0.98:
            messages.append(f"μ below fast envelope ({fast:.0f})")
        elif np.isfinite(slow) and self.target.mean > slow * 1.02:
            messages.append(f"μ above slow envelope ({slow:.2e})")
        if self.target.cv < cv_min - 0.01:
            messages.append(f"CV below floor ({cv_min:.3f})")
        if self.target.hit_cap:
            messages.append("target tail reaches the 50,000-step cap")
        self.reachability_info.setText(
            "Reachability: " + ("; ".join(messages) if messages else "inside estimated pool envelope")
        )
        self._refresh_plots()

    def _start_optimization(self) -> None:
        if self.target is None:
            self.status.setText("Cannot optimize: build a valid target first.")
            return
        self.stage1_losses.clear()
        self.stage2_losses.clear()
        self.result = None
        self.worker = OptimizationWorker(
            self.pool,
            self.target,
            stage1_iterations=self.stage1_iterations.value(),
            stage2_iterations=self.stage2_iterations.value(),
            draw_stride=self.draw_stride.value(),
            seed=self.seed.value(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_complete)
        self.worker.failed.connect(self._on_failure)
        self.worker.finished.connect(self._release_worker)
        self.worker.start()
        self._set_configuration_enabled(False)
        self.stop_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.status.setText("Status: optimizing…")

    def _stop_optimization(self) -> None:
        if self.worker is not None:
            self.worker.stop_event.set()
            self.status.setText("Stopping after the current proposal…")

    def _on_progress(self, progress: OptimizationProgress) -> None:
        if progress.stage == "moments":
            step = progress.iteration
            self.stage1_losses.append((step, progress.current_loss))
            stage = "Stage 1 (moments)"
        else:
            step = self.stage1_iterations.value() + progress.iteration
            self.stage2_losses.append(
                (step, progress.current_loss, progress.best_loss)
            )
            stage = "Stage 2 (CDF L1)"
        self._refresh_loss_plot()
        self._refresh_pdf_plot(progress.weights)
        self._refresh_ordering_plot(progress.weights)
        self.status.setText(
            f"{stage}: {progress.iteration}/{progress.total_iterations} | "
            f"μ={progress.mean:.1f} | CV={progress.cv:.3f} | "
            f"KS={progress.ks:.4f} | L1={progress.cdf_l1:.4e} | "
            f"mass={progress.captured_mass:.4f}"
        )

    def _on_complete(self, result: OptimizationResult) -> None:
        self.result = result
        self._refresh_plots()
        self.export_button.setEnabled(True)
        self.status.setText(
            f"{'Stopped — best found' if result.stopped else 'Optimization complete'} | "
            f"μ={result.mean:.1f} (target {result.target.mean:.1f}) | "
            f"CV={result.cv:.3f} (target {result.target.cv:.3f}) | "
            f"KS={result.ks:.4f} | loss={result.loss:.4e} | "
            f"captured mass={result.captured_mass:.4f}"
        )
        self._worker_finished()

    def _on_failure(self, message: str) -> None:
        self.status.setText(f"Optimization failed: {message}")
        QMessageBox.critical(self, "Optimization failed", message)
        self._worker_finished()

    def _worker_finished(self) -> None:
        self._set_configuration_enabled(True)
        self.stop_button.setEnabled(False)

    def _release_worker(self) -> None:
        self.worker = None

    def _set_configuration_enabled(self, enabled: bool) -> None:
        controls = [
            self.n_sites,
            self.min_weight,
            self.max_weight,
            self.seed,
            self.import_button,
            self.resample_button,
            self.distribution,
            self.autoscale_button,
            *self.parameter_widgets,
            self.stage1_iterations,
            self.stage2_iterations,
            self.draw_stride,
            self.show_cdf,
            self.log_pdf,
            self.run_button,
        ]
        for control in controls:
            control.setEnabled(enabled)

    def _export_result(self) -> None:
        if self.result is None:
            return
        suggested = f"engineered_b_N{self.result.weights.size}_seed{self.seed.value()}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export optimized ordering", suggested, "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            destination = export_ordering_csv(path, self.result)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Could not export ordering", str(error))
            return
        self.status.setText(f"Saved optimized ordering to {destination}")

    def _refresh_plots(self) -> None:
        if self.target is None:
            return
        self._refresh_pdf_plot(self.result.weights if self.result else None)
        self._refresh_loss_plot()
        self._refresh_ordering_plot(
            self.result.weights if self.result is not None else self.pool
        )

    def _refresh_pdf_plot(self, weights: Sequence[float] | None = None) -> None:
        if self.target is None:
            return
        axis = self.ax_pdf
        axis.clear()
        support = np.arange(self.pool.size, self.target.pmf.size + 1, 2)
        indices = support - 1
        use_cdf = self.show_cdf.isChecked()
        target_values = self.target.cdf if use_cdf else self.target.pmf
        axis.plot(support, target_values[indices], "k--", label="Target")
        if not use_cdf:
            axis.fill_between(support, target_values[indices], color="royalblue", alpha=0.15)
        if weights is not None:
            pdf = (
                self.result.fpt_pmf
                if self.result is not None and np.array_equal(weights, self.result.weights)
                else calc_fpt_pdf_m1(weights, self.target.pmf.size)
            )
            values = np.cumsum(pdf) if use_cdf else pdf
            axis.plot(support, values[indices], color="crimson", label="Engineered")
        axis.set_title("Parity-strict FPT distribution")
        axis.set_xlabel("Time step t")
        axis.set_ylabel("CDF F(t)" if use_cdf else "P(t)")
        if self.log_pdf.isChecked() and not use_cdf:
            axis.set_yscale("log")
            axis.set_ylim(bottom=1e-12)
        axis.legend(loc="best")
        self.canvas.draw_idle()

    def _refresh_loss_plot(self) -> None:
        axis = self.ax_loss
        axis.clear()
        if self.stage1_losses:
            x, y = zip(*self.stage1_losses)
            axis.plot(x, np.maximum(y, 1e-12), label="Stage 1 (moments)")
        if self.stage2_losses:
            x, current, best = zip(*self.stage2_losses)
            axis.plot(x, np.maximum(current, 1e-12), alpha=0.55, label="Stage 2 (current)")
            axis.plot(x, np.maximum(best, 1e-12), color="crimson", label="Best so far")
        axis.set_title("Annealing loss trajectory")
        axis.set_xlabel("Optimization step")
        axis.set_ylabel("Loss")
        axis.set_yscale("log")
        if self.stage1_losses or self.stage2_losses:
            axis.legend(loc="best")
        self.canvas.draw_idle()

    def _refresh_ordering_plot(self, weights: Sequence[float]) -> None:
        values = np.asarray(weights, dtype=np.float64)
        if values.size == 0:
            return
        sites = np.arange(1, values.size + 1)
        self.ax_weights.clear()
        if not self.imported_pool:
            self.ax_weights.axhspan(
                self.min_weight.value(), self.max_weight.value(),
                color="steelblue", alpha=0.1
            )
        self.ax_weights.step(sites, values, where="mid", color="steelblue")
        self.ax_weights.scatter(sites, values, s=12, color="midnightblue")
        self.ax_weights.set_ylim(0, 1)
        self.ax_weights.set_title("Disorder ordering bᵢ")
        self.ax_weights.set_xlabel("Site index i")
        self.ax_weights.set_ylabel("Right-jump probability bᵢ")

        self.ax_potential.clear()
        self.ax_potential.plot(
            np.arange(values.size + 1), effective_potential(values), color="teal"
        )
        self.ax_potential.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        self.ax_potential.set_title("Effective potential landscape")
        self.ax_potential.set_xlabel("Site m")
        self.ax_potential.set_ylabel("V(m)")
        self.canvas.draw_idle()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop_event.set()
            self.worker.wait()
        event.accept()


def main() -> int:
    """Start the graphical workbench."""
    app = QApplication.instance() or QApplication([])
    window = FPTWorkbenchWindow()
    window.show()
    return app.exec()
