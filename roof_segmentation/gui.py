"""Tkinter interface for the Roof Segmentation app."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tkinter import Button, Frame, Label, Tk, filedialog, messagebox

from roof_segmentation.segmentation import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SegmentationResult,
    default_output_dir,
    segment_roofs,
)


class RoofSegmentationApp:
    """Desktop application for selecting and segmenting aerial images."""

    def __init__(self, master: Tk) -> None:
        self.master = master
        self.output_dir = default_output_dir()
        self.last_result: SegmentationResult | None = None

        master.title("Roof Segmentation")
        master.geometry("680x320")
        master.minsize(520, 260)

        container = Frame(master, padx=24, pady=24)
        container.pack(fill="both", expand=True)

        self.status_label = Label(
            container,
            text="Selecione uma imagem aérea para segmentar telhados.",
            anchor="w",
            justify="left",
            wraplength=600,
        )
        self.status_label.pack(fill="x", pady=(0, 18))

        self.select_button = Button(
            container,
            text="Selecionar imagem",
            command=self.select_image,
            width=24,
        )
        self.select_button.pack(anchor="w", pady=4)

        self.open_folder_button = Button(
            container,
            text="Abrir pasta de saída",
            command=self.open_output_folder,
            width=24,
        )
        self.open_folder_button.pack(anchor="w", pady=4)

        self.quit_button = Button(container, text="Sair", command=master.destroy, width=24)
        self.quit_button.pack(anchor="w", pady=4)

        self.output_label = Label(
            container,
            text=f"Pasta de saída: {self.output_dir}",
            anchor="w",
            justify="left",
            wraplength=600,
        )
        self.output_label.pack(fill="x", pady=(18, 0))

    def select_image(self) -> None:
        image_patterns = " ".join(
            f"*{extension}" for extension in sorted(SUPPORTED_IMAGE_EXTENSIONS)
        )
        file_path = filedialog.askopenfilename(
            title="Selecione uma imagem aérea",
            filetypes=[
                ("Imagens", image_patterns),
                ("Todos os arquivos", "*.*"),
            ],
        )

        if not file_path:
            return

        self._set_busy(True)
        try:
            self.last_result = segment_roofs(file_path, self.output_dir)
        except Exception as exc:  # noqa: BLE001 - GUI needs to surface user-facing failures.
            messagebox.showerror("Erro na segmentação", str(exc))
            self.status_label.config(text="Não foi possível processar a imagem selecionada.")
        else:
            result = self.last_result
            self.status_label.config(
                text=(
                    "Segmentação concluída: "
                    f"{result.contours_kept} regiões mantidas "
                    f"de {result.contours_found} detectadas.\n"
                    f"Imagem salva em: {result.output_path}"
                )
            )
        finally:
            self._set_busy(False)

    def open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            _open_folder(self.output_dir)
        except OSError as exc:
            messagebox.showerror("Erro ao abrir pasta", str(exc))

    def _set_busy(self, is_busy: bool) -> None:
        state = "disabled" if is_busy else "normal"
        self.select_button.config(state=state)
        self.open_folder_button.config(state=state)
        status_text = "Processando imagem..." if is_busy else self.status_label.cget("text")
        self.status_label.config(text=status_text)
        self.master.update_idletasks()


def _open_folder(folder: Path) -> None:
    if sys.platform == "win32":
        os.startfile(folder)  # type: ignore[attr-defined]
        return

    command = ["open", str(folder)] if sys.platform == "darwin" else ["xdg-open", str(folder)]
    subprocess.run(command, check=True)


def main() -> int:
    root = Tk()
    RoofSegmentationApp(root)
    root.mainloop()
    return 0
