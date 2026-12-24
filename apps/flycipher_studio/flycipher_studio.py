#!/usr/bin/env python3
"""
FlyCipher Studio — Apple-inspired desktop viewer for FlyCipher V3.

Run from the FlyCipher brain project root:
    python apps/flycipher_studio/flycipher_studio.py

This app imports the existing MB-2.0 engine but does not modify it.
Query labels are opened only after each episode's predictions have been
generated. The app shows a live episode stream, aligned character comparison,
a selectable character inspector, and an episode history table.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from collections import Counter

from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QFrame, QSplitter, QListWidget,
    QListWidgetItem, QTextEdit, QPlainTextEdit, QProgressBar, QComboBox,
    QSpinBox, QFileDialog, QMessageBox, QGroupBox, QFormLayout,
    QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView
)

# Import the existing MB-2.0 module from src without editing it.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import flycipher_v3_mb as mb
    import flycipher_v3_mb20_associative as mb20
except Exception as exc:
    raise SystemExit(
        "Could not import the FlyCipher engine. Launch this app from the "
        "project folder and check that src/flycipher_v3_mb.py and "
        "src/flycipher_v3_mb20_associative.py exist.\n"
        f"Import error: {exc}"
    )


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class TrainingWorker(QThread):
    prediction_preview = Signal(dict)
    episode_ready = Signal(dict)
    progress = Signal(int, int, str)
    status = Signal(str)
    failed = Signal(str)
    finished_clean = Signal(dict)

    def __init__(self, dataset, labels, edges, annotations, workers, limit, active_kc, seed):
        super().__init__()
        self.dataset = Path(dataset)
        self.labels = Path(labels)
        self.edges = Path(edges)
        self.annotations = Path(annotations) if annotations else None
        self.workers = workers
        self.limit = limit
        self.active_kc = active_kc
        self.seed = seed
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        try:
            self.status.emit("Loading episode metadata and FlyWire structure…")
            episodes = [
                ep for ep in read_jsonl(self.dataset)
                if ep.get("split") == "train"
            ]
            if self.limit > 0:
                episodes = episodes[:self.limit]
            if not episodes:
                raise RuntimeError("No training episodes found.")

            biology = mb.load_biology(self.edges, self.annotations)
            model = mb.FlyWireMushroomBody(
                biology, active_kc=self.active_kc, seed=self.seed
            )
            mb20._WORKER_MODEL = model

            self.status.emit("Learning support mappings and predicting queries…")
            predictions = []
            total = len(episodes)

            # Phase 1: predict every query without opening query labels.
            for index, episode in enumerate(episodes, start=1):
                if self._stop_requested:
                    break
                result = mb20.process_episode(episode)
                predictions.append((episode, result))
                self.prediction_preview.emit({
                    "episode_id": result["episode_id"],
                    "ciphertext": episode["query_ciphertext"],
                    "kc_prediction": result["kc_prediction"],
                    "mbon_prediction": result["mbon_prediction"],
                    "direct_prediction": result["direct_prediction"],
                    "query_length": len(episode["query_ciphertext"]),
                })
                self.progress.emit(index, total, result["episode_id"])

            # Phase 2: after all generated predictions are complete, open labels.
            self.status.emit(
                "All predictions complete. Loading isolated labels for evaluation…"
            )
            label_map = {
                row["episode_id"]: row["query_plaintext"]
                for row in read_jsonl(self.labels)
            }

            all_scores = {name: [0, 0] for name in ("kc", "mbon", "direct")}
            exact = {name: 0 for name in ("kc", "mbon", "direct")}

            for episode, result in predictions:
                eid = result["episode_id"]
                if eid not in label_map:
                    raise KeyError(f"Missing query label for {eid}")
                truth = label_map[eid]
                ciphertext = episode["query_ciphertext"]
                support_ciphertext = episode["support_ciphertext"]

                scores = {}
                unseen_scores = {}
                for name in ("kc", "mbon", "direct"):
                    prediction = result[f"{name}_prediction"]
                    score = mb20.score_prediction(prediction, truth)
                    unseen = mb20.score_unseen_symbols(
                        prediction, truth, ciphertext, support_ciphertext
                    )
                    scores[name] = score
                    unseen_scores[name] = unseen
                    all_scores[name][0] += score["correct"]
                    all_scores[name][1] += score["characters"]
                    exact[name] += int(score["exact_recovery"])

                self.episode_ready.emit({
                    "episode_id": eid,
                    "split": result["split"],
                    "ciphertext": ciphertext,
                    "truth": truth,
                    "support_ciphertext": support_ciphertext,
                    "support_plaintext": episode["support_plaintext"],
                    "predictions": {
                        name: result[f"{name}_prediction"]
                        for name in ("kc", "mbon", "direct")
                    },
                    "scores": scores,
                    "unseen_scores": unseen_scores,
                    "query_symbol_coverage": result["query_symbol_coverage"],
                    "query_char_coverage": result["query_char_coverage"],
                    "unseen_query_symbols": result["unseen_query_symbols"],
                })

            completed = len(predictions)
            summaries = {}
            for name, (correct, chars) in all_scores.items():
                summaries[name] = {
                    "accuracy": correct / chars if chars else 0.0,
                    "correct": correct,
                    "characters": chars,
                    "exact": exact[name],
                    "episodes": completed,
                }
            self.finished_clean.emit({
                "completed": completed,
                "total": total,
                "summaries": summaries,
                "stopped": self._stop_requested,
            })
        except Exception:
            self.failed.emit(traceback.format_exc())


class MetricCard(QFrame):
    def __init__(self, title, value="—", detail=""):
        super().__init__()
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 12, 15, 12)
        self.heading = QLabel(title.upper())
        self.heading.setObjectName("metricHeading")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")
        self.detail_label = QLabel(detail)
        self.detail_label.setObjectName("muted")
        layout.addWidget(self.heading)
        layout.addWidget(self.value_label)
        layout.addWidget(self.detail_label)

    def update_value(self, value, detail=""):
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class NumItem(QTableWidgetItem):
    """Table item that displays text but sorts by a numeric value."""
    def __init__(self, text, number):
        super().__init__(text)
        self._number = float(number)
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        if isinstance(other, NumItem):
            return self._number < other._number
        return super().__lt__(other)


class FlyCipherStudio(QMainWindow):
    HISTORY_COLUMNS = [
        "Episode", "KC acc.", "MBON acc.", "Direct acc.",
        "Query chars", "Symbol coverage", "Unseen symbols",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlyCipher Studio")
        self.resize(1450, 920)
        self.setMinimumSize(1100, 720)
        self.current = None
        self.worker = None
        self.episode_payloads = {}
        self.selected_method = "kc"
        self._build_ui()
        self._apply_style()
        self._set_ready_state()
        self.show_page(0)

        # Ctrl+B (Cmd+B on macOS) toggles the sidebar.
        self.sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self.sidebar_shortcut.activated.connect(self.toggle_sidebar)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---------------- Sidebar ----------------
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(235)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(18, 22, 18, 18)
        side.setSpacing(12)

        brand = QLabel("◉  FlyCipher")
        brand.setObjectName("brand")
        side.addWidget(brand)
        sub = QLabel("STUDIO")
        sub.setObjectName("sidebarCaption")
        side.addWidget(sub)
        side.addSpacing(18)

        self.nav_lab = QPushButton("⌘   Cryptanalysis Lab")
        self.nav_lab.setObjectName("navActive")
        self.nav_lab.setCursor(Qt.PointingHandCursor)
        self.nav_lab.clicked.connect(lambda: self.show_page(0))
        side.addWidget(self.nav_lab)

        self.nav_runs = QPushButton("◷   Episode History")
        self.nav_runs.setObjectName("navButton")
        self.nav_runs.setCursor(Qt.PointingHandCursor)
        self.nav_runs.clicked.connect(lambda: self.show_page(1))
        side.addWidget(self.nav_runs)

        self.nav_export = QPushButton("⇩   Export Results")
        self.nav_export.setObjectName("navButton")
        self.nav_export.setCursor(Qt.PointingHandCursor)
        self.nav_export.clicked.connect(self.export_results)
        side.addWidget(self.nav_export)
        side.addStretch(1)

        engine = QLabel("ENGINE")
        engine.setObjectName("sidebarCaption")
        side.addWidget(engine)
        self.engine_label = QLabel("MB-2.0 · Associative Memory")
        self.engine_label.setObjectName("sidebarEngine")
        self.engine_label.setWordWrap(True)
        side.addWidget(self.engine_label)
        self.status_dot = QLabel("●  Ready")
        self.status_dot.setObjectName("statusReady")
        side.addWidget(self.status_dot)
        outer.addWidget(self.sidebar)

        # ---------------- Main area ----------------
        main = QWidget()
        main.setObjectName("mainArea")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(28, 14, 28, 24)
        main_layout.setSpacing(10)
        outer.addWidget(main, 1)

        # Header row with the sidebar toggle (always visible on every page).
        header = QHBoxLayout()
        self.sidebar_toggle = QPushButton("☰")
        self.sidebar_toggle.setObjectName("sidebarToggle")
        self.sidebar_toggle.setCursor(Qt.PointingHandCursor)
        self.sidebar_toggle.setToolTip("Hide / show sidebar (Ctrl+B)")
        self.sidebar_toggle.setFixedSize(34, 30)
        self.sidebar_toggle.clicked.connect(self.toggle_sidebar)
        header.addWidget(self.sidebar_toggle)
        header.addStretch(1)
        main_layout.addLayout(header)

        self.pages = QStackedWidget()
        main_layout.addWidget(self.pages, 1)

        self.pages.addWidget(self._build_lab_page())
        self.pages.addWidget(self._build_history_page())

    def _build_lab_page(self):
        page = QWidget()
        page.setObjectName("mainArea")
        lab = QVBoxLayout(page)
        lab.setContentsMargins(0, 0, 0, 0)
        lab.setSpacing(16)

        top = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Cryptanalysis Lab")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Observe the model learn, predict and make mistakes.")
        subtitle.setObjectName("muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        top.addLayout(titles)
        top.addStretch(1)
        self.run_button = QPushButton("▶  Start training")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.start_training)
        top.addWidget(self.run_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("secondaryButton")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_training)
        top.addWidget(self.stop_button)
        lab.addLayout(top)

        settings = QFrame()
        settings.setObjectName("settingsPanel")
        form = QHBoxLayout(settings)
        form.setContentsMargins(14, 10, 14, 10)
        form.setSpacing(12)
        self.dataset_edit = self._path_control("Dataset", "data/flycipher_v3/episodes.jsonl", form, False)
        self.labels_edit = self._path_control("Labels", "data/flycipher_v3/query_labels.jsonl", form, False)
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(4)
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(0, 10000)
        self.limit_spin.setValue(0)
        self.limit_spin.setSpecialValueText("All")
        self.active_spin = QSpinBox()
        self.active_spin.setRange(1, 5176)
        self.active_spin.setValue(48)
        for label, widget in (
            ("Workers", self.workers_spin),
            ("Episode limit", self.limit_spin),
            ("Active KCs", self.active_spin),
        ):
            column = QVBoxLayout()
            caption = QLabel(label)
            caption.setObjectName("smallLabel")
            column.addWidget(caption)
            column.addWidget(widget)
            form.addLayout(column)
        lab.addWidget(settings)

        cards = QHBoxLayout()
        self.progress_card = MetricCard("Progress", "0 / 0", "Episodes completed")
        self.kc_card = MetricCard("KC accuracy", "—", "Awaiting predictions")
        self.mbon_card = MetricCard("MBON accuracy", "—", "Awaiting predictions")
        self.direct_card = MetricCard("Direct lookup", "—", "Reference baseline")
        for card in (self.progress_card, self.kc_card, self.mbon_card, self.direct_card):
            cards.addWidget(card)
        lab.addLayout(cards)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(7)
        lab.addWidget(self.progress_bar)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        lab.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(10)

        episode_header = QHBoxLayout()
        episode_title = QLabel("Episodes")
        episode_title.setObjectName("sectionTitle")
        episode_header.addWidget(episode_title)
        episode_header.addStretch(1)
        self.episode_count = QLabel("0")
        self.episode_count.setObjectName("muted")
        episode_header.addWidget(self.episode_count)
        left_layout.addLayout(episode_header)
        self.episode_list = QListWidget()
        self.episode_list.currentItemChanged.connect(self.select_episode)
        left_layout.addWidget(self.episode_list, 1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(115)
        self.log.setPlaceholderText("Training activity will appear here…")
        left_layout.addWidget(self.log)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(10)

        controls = QHBoxLayout()
        inspect_title = QLabel("Live decryption")
        inspect_title.setObjectName("sectionTitle")
        controls.addWidget(inspect_title)
        controls.addStretch(1)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["KC associative memory", "MBON associative memory", "Direct lookup"])
        self.method_combo.currentIndexChanged.connect(self.change_method)
        controls.addWidget(self.method_combo)
        right_layout.addLayout(controls)

        self.cipher_text = self._text_panel("CIPHERTEXT · QUERY INPUT")
        self.output_text = self._text_panel("MODEL OUTPUT · PREDICTION")
        self.truth_text = self._text_panel("CORRECT PLAINTEXT · EVALUATION ONLY")
        right_layout.addWidget(self.cipher_text[0], 1)
        right_layout.addWidget(self.output_text[0], 1)
        right_layout.addWidget(self.truth_text[0], 1)

        legend = QHBoxLayout()
        legend.addWidget(self._legend_dot("#20A36A", "Correct"))
        legend.addWidget(self._legend_dot("#D94A4A", "Incorrect"))
        legend.addWidget(self._legend_dot("#D39A35", "Unseen in support"))
        legend.addStretch(1)
        right_layout.addLayout(legend)

        inspector = QFrame()
        inspector.setObjectName("inspector")
        insp = QHBoxLayout(inspector)
        insp.setContentsMargins(14, 10, 14, 10)
        self.char_info = QLabel("Select a character in the model output to inspect it.")
        self.char_info.setObjectName("inspectorText")
        self.char_info.setWordWrap(True)
        insp.addWidget(self.char_info, 1)
        right_layout.addWidget(inspector)
        splitter.addWidget(right)
        splitter.setSizes([270, 900])
        return page

    def _build_history_page(self):
        page = QWidget()
        page.setObjectName("mainArea")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        top = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Episode History")
        title.setObjectName("pageTitle")
        self.history_subtitle = QLabel("No episodes yet. Run training to populate this list.")
        self.history_subtitle.setObjectName("muted")
        titles.addWidget(title)
        titles.addWidget(self.history_subtitle)
        top.addLayout(titles)
        top.addStretch(1)
        open_btn = QPushButton("Open in Lab")
        open_btn.setObjectName("secondaryButton")
        open_btn.clicked.connect(self.open_selected_history)
        top.addWidget(open_btn)
        layout.addLayout(top)

        self.history_table = QTableWidget(0, len(self.HISTORY_COLUMNS))
        self.history_table.setHorizontalHeaderLabels(self.HISTORY_COLUMNS)
        self.history_table.setObjectName("historyTable")
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setShowGrid(False)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setSortingEnabled(True)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.history_table.cellDoubleClicked.connect(lambda r, c: self.open_selected_history())
        layout.addWidget(self.history_table, 1)

        hint = QLabel("Double-click a row (or press Open in Lab) to inspect that episode's characters.")
        hint.setObjectName("muted")
        layout.addWidget(hint)
        return page

    def _path_control(self, name, default, parent_layout, browse=True):
        column = QVBoxLayout()
        label = QLabel(name)
        label.setObjectName("smallLabel")
        edit = QLineEditCompat(default)
        edit.setMinimumWidth(205)
        column.addWidget(label)
        column.addWidget(edit)
        parent_layout.addLayout(column)
        return edit

    def _text_panel(self, heading):
        frame = QFrame()
        frame.setObjectName("textPanel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(13, 10, 13, 10)
        label = QLabel(heading)
        label.setObjectName("smallLabel")
        edit = QTextEdit()
        edit.setReadOnly(True)
        edit.setLineWrapMode(QTextEdit.WidgetWidth)
        edit.setObjectName("comparisonText")
        edit.setFont(QFont("SF Mono", 12))
        edit.cursorPositionChanged.connect(self.inspect_cursor)
        layout.addWidget(label)
        layout.addWidget(edit, 1)
        return frame, edit

    def _legend_dot(self, color, text):
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        dot = QLabel("●")
        dot.setStyleSheet(f"color:{color};")
        row.addWidget(dot)
        label = QLabel(text)
        label.setObjectName("muted")
        row.addWidget(label)
        return wrap

    def _apply_style(self):
        self.setStyleSheet("""
        QMainWindow, #mainArea { background: #F5F5F7; }
        #sidebar { background: #202124; }
        #brand { color: #FFFFFF; font-size: 19px; font-weight: 700; }
        #sidebarCaption { color: #85858D; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
        #sidebarEngine { color: #D5D5DA; font-size: 12px; }
        #statusReady { color: #55C98A; font-size: 11px; }
        #navActive { background: #38393F; color: white; border: 0; text-align: left; padding: 11px; border-radius: 8px; }
        #navButton { background: transparent; color: #A8A8B0; border: 0; text-align: left; padding: 11px; border-radius: 8px; }
        #navButton:hover { background: #2C2D32; color: white; }
        #sidebarToggle { background: white; color: #33333A; border: 1px solid #DCDCE1; border-radius: 8px; font-size: 15px; }
        #sidebarToggle:hover { background: #ECECF0; }
        #pageTitle { color: #17171A; font-size: 27px; font-weight: 700; }
        #sectionTitle { color: #202024; font-size: 15px; font-weight: 650; }
        #muted { color: #85858D; font-size: 11px; }
        #smallLabel, #metricHeading { color: #85858D; font-size: 9px; font-weight: 700; letter-spacing: .7px; }
        #settingsPanel, #metricCard, #textPanel, #inspector { background: white; border: 1px solid #E7E7EB; border-radius: 12px; }
        #metricCard { min-width: 130px; }
        #metricValue { color: #18181B; font-size: 22px; font-weight: 700; }
        #primaryButton { background: #1479E8; color: white; border: 0; border-radius: 9px; padding: 10px 16px; font-weight: 650; }
        #primaryButton:disabled { background: #A9C9EE; }
        #secondaryButton { background: white; color: #33333A; border: 1px solid #DCDCE1; border-radius: 9px; padding: 10px 16px; }
        QSpinBox, QComboBox, QLineEdit { background: #FAFAFB; border: 1px solid #E2E2E7; border-radius: 7px; padding: 6px; color: #242429; }
        QListWidget { background: white; border: 1px solid #E7E7EB; border-radius: 10px; padding: 5px; outline: 0; }
        QListWidget::item { padding: 10px 8px; border-radius: 7px; color: #33333A; }
        QListWidget::item:selected { background: #E8F1FD; color: #145EB5; }
        #historyTable { background: white; alternate-background-color: #FAFAFB; border: 1px solid #E7E7EB; border-radius: 10px; color: #33333A; outline: 0; }
        #historyTable::item { padding: 6px 8px; }
        #historyTable::item:selected { background: #E8F1FD; color: #145EB5; }
        QHeaderView::section { background: #F5F5F7; color: #85858D; border: 0; border-bottom: 1px solid #E7E7EB; padding: 8px; font-size: 10px; font-weight: 700; }
        #comparisonText { background: #FBFBFC; color: #242429; border: 0; selection-background-color: #BBD8FA; }
        QProgressBar { background: #E7E7EC; border: 0; border-radius: 3px; }
        QProgressBar::chunk { background: #1683E8; border-radius: 3px; }
        QPlainTextEdit { background: #202124; color: #C8D2DC; border: 0; border-radius: 9px; padding: 7px; font-family: 'SF Mono'; font-size: 10px; }
        #inspectorText { color: #3B3B42; font-size: 12px; }
        """)

    def _set_ready_state(self):
        self.status_dot.setText("●  Ready · MB-2.0")
        self.log.appendPlainText("Ready. Select Start training to run the existing MB-2.0 engine.")

    def _log(self, text):
        self.log.appendPlainText(text)

    # ------------------------------------------------------- Navigation
    def show_page(self, index):
        self.pages.setCurrentIndex(index)
        for button, active in ((self.nav_lab, index == 0), (self.nav_runs, index == 1)):
            button.setObjectName("navActive" if active else "navButton")
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def toggle_sidebar(self):
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        self.sidebar_toggle.setToolTip(
            "Show sidebar (Ctrl+B)" if visible else "Hide sidebar (Ctrl+B)"
        )

    # ---------------------------------------------------------- History
    def _add_history_row(self, payload):
        table = self.history_table
        table.setSortingEnabled(False)
        row = table.rowCount()
        table.insertRow(row)

        eid_item = QTableWidgetItem(payload["episode_id"])
        eid_item.setData(Qt.UserRole, payload["episode_id"])
        table.setItem(row, 0, eid_item)

        for col, method in ((1, "kc"), (2, "mbon"), (3, "direct")):
            acc = payload["scores"][method]["accuracy"]
            table.setItem(row, col, NumItem(f"{acc:.2%}", acc))

        qlen = len(payload["ciphertext"])
        table.setItem(row, 4, NumItem(f"{qlen:,}", qlen))
        cov = payload["query_char_coverage"]
        table.setItem(row, 5, NumItem(f"{cov:.2%}", cov))
        unseen = payload["unseen_query_symbols"]
        unseen_n = len(unseen) if hasattr(unseen, "__len__") else unseen
        table.setItem(row, 6, NumItem(str(unseen_n), unseen_n))
        table.setSortingEnabled(True)
        self.history_subtitle.setText(f"{table.rowCount()} episodes completed in this run.")

    def open_selected_history(self):
        rows = self.history_table.selectionModel().selectedRows()
        if not rows:
            return
        eid = self.history_table.item(rows[0].row(), 0).data(Qt.UserRole)
        for i in range(self.episode_list.count()):
            item = self.episode_list.item(i)
            if item.data(Qt.UserRole) == eid:
                self.episode_list.setCurrentItem(item)
                break
        self.show_page(0)

    # --------------------------------------------------------- Training
    def start_training(self):
        if self.worker and self.worker.isRunning():
            return
        dataset = self.dataset_edit.text().strip()
        labels = self.labels_edit.text().strip()
        if not Path(dataset).exists() or not Path(labels).exists():
            QMessageBox.warning(self, "Files not found",
                "Check that the dataset and labels paths exist relative to the FlyCipher project folder.")
            return
        edges = str(mb.DEFAULT_EDGES)
        annotations = str(mb.DEFAULT_ANNOTATIONS) if mb.DEFAULT_ANNOTATIONS else ""
        self.episode_list.clear()
        self.episode_payloads.clear()
        self.history_table.setRowCount(0)
        self.history_subtitle.setText("No episodes yet. Run training to populate this list.")
        self.current = None
        self._clear_panels()
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_dot.setText("●  Running")
        self.log.clear()
        self.log.appendPlainText("Starting FlyCipher MB-2.0…")
        self.worker = TrainingWorker(
            dataset, labels, edges, annotations,
            self.workers_spin.value(), self.limit_spin.value(),
            self.active_spin.value(), 42
        )
        self.worker.prediction_preview.connect(self.show_prediction_preview)
        self.worker.episode_ready.connect(self.add_episode)
        self.worker.progress.connect(self.update_progress)
        self.worker.status.connect(self._log)
        self.worker.failed.connect(self.training_failed)
        self.worker.finished_clean.connect(self.training_finished)
        self.worker.start()

    def stop_training(self):
        if self.worker:
            self.worker.stop()
            self.status_dot.setText("●  Stopping…")
            self._log("Stop requested; finishing the current episode.")

    def show_prediction_preview(self, preview):
        # Show live predictions while keeping query truth isolated.
        self._set_text(self.cipher_text[1], preview["ciphertext"])
        self._set_text(self.output_text[1], preview["kc_prediction"])
        self.truth_text[1].setPlainText(
            "Ground truth is locked during prediction. It will appear after "
            "all query predictions have been generated."
        )
        self.char_info.setText(
            f"{preview['episode_id']} · Prediction generated · "
            f"{preview['query_length']:,} query characters · "
            "Evaluation labels not yet loaded."
        )

    def add_episode(self, payload):
        self.episode_payloads[payload["episode_id"]] = payload
        item = QListWidgetItem(f"●  {payload['episode_id']}     {payload['scores']['kc']['accuracy']:.1%}")
        item.setData(Qt.UserRole, payload["episode_id"])
        self.episode_list.addItem(item)
        self.episode_count.setText(str(len(self.episode_payloads)))
        self.episode_list.setCurrentItem(item)
        self._add_history_row(payload)
        self._log(
            f"{payload['episode_id']}  ·  KC {payload['scores']['kc']['accuracy']:.1%}  "
            f"· MBON {payload['scores']['mbon']['accuracy']:.1%}"
        )
        self._update_running_cards()

    def update_progress(self, done, total, episode_id):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        self.progress_card.update_value(f"{done} / {total}", f"Last: {episode_id}")

    def _update_running_cards(self):
        if not self.episode_payloads:
            return
        for method, card in (("kc", self.kc_card), ("mbon", self.mbon_card), ("direct", self.direct_card)):
            correct = sum(p["scores"][method]["correct"] for p in self.episode_payloads.values())
            chars = sum(p["scores"][method]["characters"] for p in self.episode_payloads.values())
            card.update_value(f"{correct/chars:.2%}" if chars else "—", f"{correct:,} / {chars:,} characters")

    def select_episode(self, current, previous):
        if not current:
            return
        eid = current.data(Qt.UserRole)
        self.current = self.episode_payloads.get(eid)
        if self.current:
            self.render_current()

    def change_method(self, index):
        self.selected_method = ("kc", "mbon", "direct")[index]
        if self.current:
            self.render_current()

    def render_current(self):
        p = self.current
        if not p:
            return
        method = self.selected_method
        prediction = p["predictions"][method]
        truth = p["truth"]
        cipher = p["ciphertext"]
        known = set(p["support_ciphertext"])
        self._set_text(self.cipher_text[1], cipher)
        self._set_text(self.truth_text[1], truth)
        self._set_coloured_prediction(self.output_text[1], prediction, truth, cipher, known)
        score = p["scores"][method]
        self.char_info.setText(
            f"{p['episode_id']}   ·   {method.upper()}   ·   "
            f"{score['correct']:,}/{score['characters']:,} correct "
            f"({score['accuracy']:.2%})   ·   "
            f"support coverage {p['query_char_coverage']:.2%}   ·   "
            f"unseen symbols {p['unseen_query_symbols']}"
        )

    def _set_text(self, widget, text):
        widget.setPlainText(self._visible(text))

    def _visible(self, text):
        # Render whitespace/control characters visibly while preserving a readable view.
        out = []
        for c in text:
            if c == " ":
                out.append("·")
            elif c == "\n":
                out.append("↵\n")
            elif c == "\t":
                out.append("⇥")
            elif ord(c) < 32 or ord(c) == 127:
                out.append(f"‹{ord(c):02X}›")
            else:
                out.append(c)
        return "".join(out)

    def _set_coloured_prediction(self, widget, prediction, truth, cipher, known):
        widget.clear()
        cursor = widget.textCursor()
        cursor.movePosition(QTextCursor.Start)
        for i, char in enumerate(prediction):
            fmt = QTextCharFormat()
            if i >= len(truth) or i >= len(cipher):
                fmt.setForeground(QColor("#D94A4A"))
            elif char != truth[i]:
                fmt.setForeground(QColor("#C43D3D"))
                fmt.setBackground(QColor("#FCE8E8"))
                fmt.setFontWeight(QFont.DemiBold)
            elif cipher[i] not in known:
                fmt.setForeground(QColor("#A36A13"))
                fmt.setBackground(QColor("#FFF3D8"))
            else:
                fmt.setForeground(QColor("#168354"))
                fmt.setBackground(QColor("#E5F5EC"))
            visible = self._visible(char)
            cursor.insertText(visible, fmt)
        widget.setTextCursor(widget.textCursor())

    def inspect_cursor(self):
        if not self.current:
            return
        widget = self.output_text[1]
        pos = widget.textCursor().position()
        # Display transform can expand control characters, so character inspection
        # is exact for printable ASCII; unusual controls still appear in text view.
        index = min(max(pos, 0), len(self.current["ciphertext"]) - 1)
        if index < 0:
            return
        p = self.current
        method = self.selected_method
        cipher = p["ciphertext"][index]
        predicted = p["predictions"][method][index]
        truth = p["truth"][index]
        is_unseen = cipher not in set(p["support_ciphertext"])
        status = "CORRECT" if predicted == truth else "INCORRECT"
        if is_unseen:
            status += " · UNSEEN CIPHERTEXT SYMBOL"
        self.char_info.setText(
            f"Position {index + 1} of {len(p['ciphertext'])}   |   "
            f"Ciphertext: {repr(cipher)} (ASCII {ord(cipher)})   |   "
            f"Predicted: {repr(predicted)}   |   "
            f"Correct: {repr(truth)}   |   {status}"
        )

    def _clear_panels(self):
        for _, widget in (self.cipher_text, self.output_text, self.truth_text):
            widget.clear()
        self.char_info.setText("Select an episode to inspect its characters.")

    def training_failed(self, error):
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_dot.setText("●  Error")
        self._log("ERROR — see dialog for traceback.")
        QMessageBox.critical(self, "FlyCipher training error", error)

    def training_finished(self, summary):
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        state = "Stopped" if summary["stopped"] else "Completed"
        self.status_dot.setText(f"●  {state}")
        self._log(f"{state}: {summary['completed']} / {summary['total']} episodes.")
        self._update_running_cards()
        self.progress_card.update_value(
            f"{summary['completed']} / {summary['total']}", state
        )

    # ----------------------------------------------------------- Export
    def export_results(self):
        if not self.episode_payloads:
            QMessageBox.information(self, "Nothing to export",
                                    "Run training first so there are results to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results",
            str(PROJECT_ROOT / "flycipher_results.json"),
            "JSON files (*.json)"
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(list(self.episode_payloads.values()), handle,
                      indent=2, ensure_ascii=False, default=str)
        self._log(f"Exported {len(self.episode_payloads)} episodes to {path}")


class QLineEditCompat(QWidget):
    """Small line edit with a browse button for paths."""
    def __init__(self, value):
        super().__init__()
        from PySide6.QtWidgets import QLineEdit
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value)
        self.edit.setMinimumWidth(205)
        self.edit.setMaximumWidth(280)
        self.edit.setToolTip("Path relative to the FlyCipher project folder, or an absolute path.")
        self.edit.textChanged.connect(lambda value: None)
        layout.addWidget(self.edit)
        self.browse = QPushButton("…")
        self.browse.setFixedWidth(30)
        self.browse.clicked.connect(self.choose)
        layout.addWidget(self.browse)

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select JSONL file", str(PROJECT_ROOT), "JSONL files (*.jsonl);;All files (*)")
        if path:
            self.edit.setText(path)

    def text(self):
        value = self.edit.text()
        p = Path(value)
        return str(p if p.is_absolute() else PROJECT_ROOT / p)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("FlyCipher Studio")
    app.setFont(QFont("Arial", 10))
    window = FlyCipherStudio()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()