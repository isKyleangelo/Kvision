from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def run(data_home=".cache/sklearn"):
    # Fetch and split before learning any preprocessing parameters.
    lfw = fetch_lfw_people(data_home=data_home, min_faces_per_person=70, resize=0.4)
    train, test, y_train, y_test = train_test_split(
        lfw.data, lfw.target, test_size=.2, random_state=42
    )
    with threadpool_limits(limits=4):
        # The held-out set is transformed, never used for fitting PCA or the SVC.
        pca = PCA(n_components=150, svd_solver="randomized", whiten=True, random_state=42)
        pca.fit(train)
        svc = SVC(kernel="rbf", class_weight="balanced").fit(pca.transform(train), y_train)
        predictions = svc.predict(pca.transform(test))
        cumulative = pca.explained_variance_ratio_.cumsum()
        # Exact training-only spectrum is a separate variance analysis.
        full = PCA(svd_solver="full").fit(train).explained_variance_ratio_.cumsum()
    return {
        "shape": lfw.images.shape, "split": [len(train), len(test)], "names": lfw.target_names,
        "report": classification_report(y_test, predictions, labels=np.arange(len(lfw.target_names)),
                                        target_names=lfw.target_names, output_dict=True, zero_division=0),
        "faces": pca.components_.reshape(150, *lfw.images.shape[1:]),
        "test": test.reshape(-1, *lfw.images.shape[1:]), "truth": y_test, "pred": predictions,
        "cumulative": cumulative, "full": full, "threshold": int(np.searchsorted(full, .9) + 1),
    }


def gallery(images, titles, columns=4, signed=False):
    rows = max(1, (len(images) + columns - 1) // columns)
    figure = Figure(figsize=(columns * 2.15, rows * 2), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False).flat
    bound = float(np.abs(images).max()) if signed else 1.
    for i, axis in enumerate(axes):
        axis.axis("off")
        if i < len(images):
            axis.imshow(images[i], cmap="gray", vmin=-bound if signed else 0, vmax=bound)
            axis.set_title(titles[i], fontsize=9)
    return figure


def figures(result):
    faces, full, cumulative = (result[k] for k in ("faces", "full", "cumulative"))
    yield "eigenfaces", gallery(faces[:12], [f"PC {i}" for i in range(1, 13)], signed=True)
    indexes = [0, 1, 2, 147, 148, 149]
    yield "comparison", gallery(faces[indexes], [f"PC {i+1}" for i in indexes], 3, signed=True)
    figure = Figure(figsize=(7.5, 3.4), layout="constrained")
    axis = figure.subplots()
    axis.plot(np.arange(1, len(full)+1), full, label="Exact training spectrum")
    axis.plot(np.arange(1, 151), cumulative, label="Randomized PCA (model)")
    axis.axhline(.9, color="black", linestyle=":", label="90% reference")
    axis.set(xlim=(1, min(len(full), max(180, result["threshold"] + 35))), ylim=(0, 1.02),
             xlabel="Components", ylabel="Cumulative explained variance")
    axis.legend(loc="lower right")
    yield "variance", figure
    failures = np.flatnonzero(result["truth"] != result["pred"])[:4]
    if len(failures):
        names = result["names"]
        titles = [f"True: {names[result['truth'][i]]}\nPred: {names[result['pred'][i]]}" for i in failures]
        yield "misclassifications", gallery(result["test"][failures], titles)


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Train and evaluate the Lab 5 eigenface model on LFW.")
    parser.add_argument("--output", type=Path, default=Path(".cache/pca"))
    args = parser.parse_args()
    result = run()
    # Keep derived face images local unless redistribution rights have been checked.
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in figures(result):
        figure.savefig(args.output / f"{name}.png", dpi=150)
    summary = {key: result[key] for key in ("shape", "split", "threshold", "report")}
    summary["variance_150"] = float(result["cumulative"][-1])
    contents = json.dumps(summary, indent=2)
    (args.output / "metrics.json").write_text(contents, encoding="utf-8")
    print(contents)


if __name__ == "__main__":
    main()
