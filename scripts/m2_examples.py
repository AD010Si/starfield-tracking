"""Crops around validation labels to inspect failure modes."""
from eval_detection import scenes, score_maps, peaks, plt, np, json, Path


report = json.loads(Path("docs/results/m2.json").read_text())
fig, axes = plt.subplots(3, 2, figsize=(7, 9), layout="constrained")
for row, (domain, case) in enumerate([("synthetic", "clean"), ("synthetic", "faint"),
                                      ("spotGEO", "geo")]):
    name, _, frames, labels = next(s for s in scenes(domain, "val")
                                   if s[1] == case and s[3][2])
    image = dict(score_maps(frames))["matched"][2]
    x, y = labels[2][0]
    pred = peaks(image)
    keep = pred[pred[:, 2] >= report[domain]["matched"]["threshold"]]
    for ax, data, title in zip(axes[row], [frames[2], image], ["Raw", "Matched response"]):
        ax.imshow(data, cmap="gray", vmin=np.percentile(data, 5), vmax=np.percentile(data, 99.95))
        ax.scatter(x, y, s=240, facecolors="none", edgecolors="cyan")
        if title != "Raw":
            ax.scatter(*keep[:, :2].T, s=100, marker="+", color="orange")
        ax.set(xlim=(x-30, x+30), ylim=(y+30, y-30), xticks=[], yticks=[],
               title=f"{name} · {title}")
fig.suptitle("Validation crops   /   Cyan circle = label   /   Orange + = detection")
fig.savefig("docs/figures/m2_examples.png", dpi=130)
