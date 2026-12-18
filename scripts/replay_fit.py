"""Interactive replay of the saved held-out forecast. No refitting required."""
import json
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("WebAgg")
    matplotlib.rcParams.update({"webagg.address": "127.0.0.1", "webagg.open_in_browser": False})

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider


def replay(report):
    cases = report["cases"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.subplots_adjust(left=.34, bottom=.21, top=.86)
    menu = RadioButtons(fig.add_axes([.015, .32, .205, .46]), list(cases))
    scrub = Slider(fig.add_axes([.34, .065, .52, .035]), "Second", 0, 20, valinit=0, valstep=1)
    button = Button(fig.add_axes([.06, .065, .11, .055]), "Play")
    timer = fig.canvas.new_timer(interval=350)

    def draw(_):
        t = int(scrub.val)
        case = cases[menu.value_selected]
        flags = "  ·  Ambiguous fit" if case["ambiguous"] else ""
        fig.suptitle(f"Held-out forecast   /   {report['utc'][-21+t]}{flags}")
        for ax, key, label in zip(axes, ("km", "arcsec"), ("Position error (km)", "Angular error (arcsec)")):
            ax.clear()
            for model, color in [("initial", "#ac522a"), ("fit", "#087978")]:
                values = case[model][key]
                ax.semilogy(values, color=color, alpha=.2)
                ax.semilogy(range(t+1), values[:t+1], color=color, lw=2,
                            label=f"{model}   {values[t]:,.2f}")
                ax.scatter(t, values[t], color=color)
            ax.set_ylabel(label)
            ax.legend(loc="center right")
        axes[-1].set_xlabel("Seconds into third pass")
        fig.canvas.draw_idle()

    def toggle(_):
        if button.label.get_text() == "Play":
            if scrub.val == 20:
                scrub.set_val(0)
            timer.start()
            button.label.set_text("Pause")
        else:
            timer.stop()
            button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance():
        if scrub.val >= 20:
            toggle(None)
        else:
            scrub.set_val(scrub.val+1)

    timer.add_callback(advance)
    menu.on_clicked(draw)
    scrub.on_changed(draw)
    button.on_clicked(toggle)
    draw(None)
    return fig, menu, scrub, button, timer


if __name__ == "__main__":
    controls = replay(json.loads(Path("docs/results/m5.json").read_text()))
    plt.show()
