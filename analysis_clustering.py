"""고객 군집 수를 비교하고, 군집 프로필과 개인별 소속을 저장한다."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from risk_model import FEATURES, RESULTS, SEED, load_data


def fit_kmeans(x, k):
    """고객×변수 행렬에 중심 k개를 적합한 KMeans 객체를 반환한다."""
    # 초기 중심을 달리해 20번 적합하고 군집 내 제곱거리 합(관성)이 가장 작은 결과를 쓴다.
    return KMeans(n_clusters=k, random_state=SEED, n_init=20).fit(x)


def compare_algorithms(sample, k):
    """같은 표준화 표본에서 두 군집화 방법의 실루엣, 인원, ARI를 반환한다."""
    # 두 알고리즘 모두 같은 표준화 좌표의 같은 행으로 다시 적합한다.
    km = fit_kmeans(sample, k).labels_
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(sample)
    # 실루엣은 군집의 분리 정도를, ARI는 군집 번호가 달라도 같은 고객끼리 묶였는지를 평가한다.
    return {
        "sample_size": len(sample),
        "kmeans_silhouette": silhouette_score(sample, km),
        "ward_silhouette": silhouette_score(sample, ward),
        "adjusted_rand_index": adjusted_rand_score(km, ward),
        "kmeans_sizes": sorted(np.bincount(km).tolist()),
        "ward_sizes": sorted(np.bincount(ward).tolist()),
    }


def compare_scaling(raw, standardized_model):
    """원단위 입력으로 같은 K를 적합해 거리 기여율과 군집별 평균을 계산한다."""
    unscaled = fit_kmeans(raw, standardized_model.n_clusters)
    # 모든 고객 쌍에 대한 제곱거리의 변수별 합은 각 열의 분산에 비례한다.
    variances = raw.var()
    groups = raw.groupby(unscaled.labels_)
    centers = groups.mean()
    centers.insert(0, "customers", groups.size())
    return {
        "raw_squared_distance_share": (variances / variances.sum()).to_dict(),
        "raw_profiles": centers.sort_values("annual_income").to_dict("records"),
        "adjusted_rand_index": adjusted_rand_score(unscaled.labels_, standardized_model.labels_),
    }


def draw_central_ellipse(ax, points, color):
    """PCA 평면에서 군집 점의 가운데 절반을 감싸는 경험적 타원을 그린다."""
    if len(points) < 3:
        return
    center = points.mean(axis=0)
    # 공분산의 고유벡터는 타원의 방향을, 고유값은 그 방향으로 점들이 퍼진 정도를 나타낸다.
    eigenvalues, axes = np.linalg.eigh(np.cov(points.T))
    if eigenvalues[0] <= 0:
        return
    offsets = (points - center) @ axes
    # 방향별 분산을 반영한 거리의 중앙값을 경계로 삼아, 관측점의 약 절반을 타원 안에 담는다.
    radius = np.sqrt(np.median((offsets ** 2 / eigenvalues).sum(axis=1)))
    height, width = 2 * radius * np.sqrt(eigenvalues)
    angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1]))
    ax.add_patch(Ellipse(center, width, height, angle=angle, fill=False,
                         edgecolor=color, linewidth=2.2, zorder=3))


def plot_clusters(scores, k, coordinates, labels, variance, out):
    # 같은 후보 K에서 관성이 얼마나 줄었는지와 실루엣이 어디서 가장 높은지를 나란히 보여준다.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for ax, metric, title in zip(axes, ["inertia", "silhouette"], ["Within-cluster inertia", "Mean silhouette"]):
        ax.plot(scores.k, scores[metric], "o-", color="#216e73")
        ax.axvline(k, color="#bb581f", ls="--", label=f"Selected K = {k}")
        ax.set(xlabel="Number of clusters (K)", ylabel=title, xticks=scores.k)
        ax.legend()
    fig.savefig(out / "k_selection.png", dpi=150)
    plt.close(fig)

    # 색은 여섯 변수로 정한 군집이고 점의 위치는 두 주성분에 투영한 좌표다.
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i in range(k):
        points = coordinates[labels == i]
        color = plt.get_cmap("tab10")(i)
        ax.scatter(*points.T, s=8, alpha=0.25, color=color,
                   label=f"C{i + 1}  (n={len(points):,})", linewidths=0)
        draw_central_ellipse(ax, points, color)
    ax.set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})",
           title="Customer clusters projected onto two principal components")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2,
              title="Ellipses enclose\ncentral 50%")
    fig.savefig(out / "pca_clusters.png", dpi=150)
    plt.close(fig)


def run_clustering(data, output=RESULTS):
    """원본 고객 표를 받아 output에 군집 결과를 저장하고 요약 사전을 반환한다."""
    raw = data[FEATURES]
    # 거리 계산 전 여섯 열을 같은 척도에 놓는다. 두 정답 열은 이 경로에 들어오지 않는다.
    x = StandardScaler().fit_transform(raw)
    # 군집 중심은 전체 고객으로 구한다. 거리 비교가 많은 실루엣 계산에는 모든 K에서 같은 고객을 쓴다.
    sample_ids = np.random.default_rng(SEED).choice(len(x), min(2500, len(x)), replace=False)
    sample = x[sample_ids]
    rows = []
    models = []
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            model = fit_kmeans(x, k)
            models.append(model)
            rows.append((k, model.inertia_, silhouette_score(sample, model.labels_[sample_ids])))
        scores = pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])
        # 실루엣이 가장 높은 K를 고정한 뒤, 알고리즘과 스케일링을 각각 바꿔 영향을 비교한다.
        best = models[scores.silhouette.idxmax()]
        comparison = compare_algorithms(sample, best.n_clusters)
        scaling = compare_scaling(raw, best)
    # C1부터 최근 연체 횟수가 적은 중심 순으로 번호를 붙인다.
    center_order = np.argsort(best.cluster_centers_[:, FEATURES.index("overdue_count_6m")])
    labels = np.argsort(center_order)[best.labels_]
    # 원본 행 번호와 중심까지의 거리는 SHAP 분석에서 군집별 대표 고객을 찾을 때 다시 쓴다.
    members = pd.DataFrame({
        "cluster": labels + 1,
        "distance": np.linalg.norm(x - best.cluster_centers_[best.labels_], axis=1),
    }, index=raw.index)
    # 소득은 만원, 연체는 횟수로 읽을 수 있도록 군집 평균은 원본 값에서 계산한다.
    groups = raw.groupby(members.cluster)
    profile = groups.mean()
    profile.insert(0, "customers", groups.size())
    # 실제 연체율은 군집을 결정한 뒤 사후 프로필에만 추가한다.
    profile["observed_overdue_rate"] = data["is_overdue"].groupby(members.cluster).mean()
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(x)
    variance = pca.explained_variance_ratio_
    report = {"k": best.n_clusters, "silhouette_sample_size": len(sample),
              "explained_variance": variance.tolist(), "comparison": comparison,
              "scaling": scaling, "pca_coefficients": [
                  dict(zip(FEATURES, axis)) for axis in pca.components_
              ]}
    output.mkdir(parents=True, exist_ok=True)
    # 표와 그림을 임시 폴더에 모두 만든 뒤 결과 폴더로 옮긴다.
    with TemporaryDirectory(dir=output) as tmp:
        out = Path(tmp)
        scores.to_csv(out / "k_selection.csv", index=False)
        members.to_csv(out / "members.csv", index_label="source_row")
        profile.to_csv(out / "profiles.csv")
        (out / "clustering.json").write_text(json.dumps(report, indent=2) + "\n")
        plot_clusters(scores, best.n_clusters, coordinates, labels, variance, out)
        for path in out.iterdir():
            path.replace(output / path.name)
    return report


if __name__ == "__main__":
    print(json.dumps(run_clustering(load_data()), indent=2))
