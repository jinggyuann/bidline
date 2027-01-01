"""Every algorithm on trial, behind one interface.

A learner gets the standardised numeric matrix the production model uses, plus
the raw rows for algorithms that read categories (course, prof) themselves.
`kind` is "reg" for a log price and "clf" for whether a section fills.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import ensemble, kernel_approximation, linear_model, neighbors, neural_network, pipeline, preprocessing, svm

THREADS = 2
CATEGORIES = ["course", "instructor", "dept", "course_school", "window_group"]


def _sk(reg, clf):
    def run(kind, xtr, ytr, xte, rtr, rte):
        fitted = (reg if kind == "reg" else clf)().fit(xtr, ytr)
        return fitted.predict(xte) if kind == "reg" else fitted.predict_proba(xte)[:, 1]

    return run


def _hgb(**settings):
    base = dict(max_depth=5, learning_rate=0.03, max_iter=400, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    base.update(settings)
    clf_settings = {key: value for key, value in base.items() if key != "loss"}
    return _sk(lambda: ensemble.HistGradientBoostingRegressor(**base), lambda: ensemble.HistGradientBoostingClassifier(**clf_settings))


def _lgb(categorical=False, **settings):
    import lightgbm

    base = dict(n_estimators=600, learning_rate=0.03, num_leaves=24, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=THREADS, random_state=0)
    base.update(settings)

    def run(kind, xtr, ytr, xte, rtr, rte):
        fitted = (lightgbm.LGBMRegressor if kind == "reg" else lightgbm.LGBMClassifier)(**base)
        if categorical:
            xtr, xte = _with_codes(xtr, xte, rtr, rte)
            fitted.fit(xtr, ytr, categorical_feature=list(range(xtr.shape[1] - len(CATEGORIES), xtr.shape[1])))
        else:
            fitted.fit(xtr, ytr)
        return fitted.predict(xte) if kind == "reg" else fitted.predict_proba(xte)[:, 1]

    return run


def _codes(rtr, rte):
    train, test = [], []
    for column in CATEGORIES:
        values = rtr[column].astype("string").fillna("?")
        known = {value: index for index, value in enumerate(sorted(values.unique()))}
        train.append(values.map(known).to_numpy(dtype=float))
        test.append(rte[column].astype("string").fillna("?").map(known).fillna(-1).to_numpy(dtype=float))
    return np.column_stack(train), np.column_stack(test)


def _with_codes(xtr, xte, rtr, rte):
    train, test = _codes(rtr, rte)
    return np.hstack([xtr, train]), np.hstack([xte, np.where(test < 0, np.nan, test)])


def _xgb(**settings):
    import xgboost

    base = dict(n_estimators=600, learning_rate=0.03, max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=5.0, n_jobs=THREADS, random_state=0, tree_method="hist")
    base.update(settings)
    return _sk(lambda: xgboost.XGBRegressor(**base), lambda: xgboost.XGBClassifier(**base))


def _cat(categorical=False, **settings):
    import catboost

    base = dict(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=5.0, verbose=0, thread_count=THREADS, random_seed=0)
    base.update(settings)

    def run(kind, xtr, ytr, xte, rtr, rte):
        fitted = (catboost.CatBoostRegressor if kind == "reg" else catboost.CatBoostClassifier)(**base)
        if categorical:
            train = pd.DataFrame(xtr).join(rtr[CATEGORIES].astype("string").fillna("?").reset_index(drop=True))
            test = pd.DataFrame(xte).join(rte[CATEGORIES].astype("string").fillna("?").reset_index(drop=True))
            train.columns = test.columns = [str(name) for name in train.columns]
            fitted.fit(train, ytr, cat_features=CATEGORIES)
            xte = test
        else:
            fitted.fit(xtr, ytr)
        return fitted.predict(xte) if kind == "reg" else fitted.predict_proba(xte)[:, 1]

    return run


def _fixed_effects(alpha_dense=300.0, weight=0.35):
    """Ridge with a shrunk intercept for every course and prof: a mixed-effects model."""
    from scipy import sparse

    def run(kind, xtr, ytr, xte, rtr, rte):
        encoder = preprocessing.OneHotEncoder(handle_unknown="ignore", min_frequency=3)
        columns = ["course", "instructor"]
        hot_train = encoder.fit_transform(rtr[columns].astype("string").fillna("?")) * weight
        hot_test = encoder.transform(rte[columns].astype("string").fillna("?")) * weight
        train = sparse.hstack([sparse.csr_matrix(xtr), hot_train]).tocsr()
        test = sparse.hstack([sparse.csr_matrix(xte), hot_test]).tocsr()
        if kind == "reg":
            return linear_model.Ridge(alpha=alpha_dense).fit(train, ytr).predict(test)
        return linear_model.LogisticRegression(C=0.05, max_iter=3000).fit(train, ytr).predict_proba(test)[:, 1]

    return run


def _residual_boost():
    """Trees fitted to what the ridge leaves over, not blended beside it."""

    def run(kind, xtr, ytr, xte, rtr, rte):
        if kind == "clf":
            return _hgb()(kind, xtr, ytr, xte, rtr, rte)
        ridge = linear_model.Ridge(alpha=300.0).fit(xtr, ytr)
        trees = ensemble.HistGradientBoostingRegressor(max_depth=4, learning_rate=0.03, max_iter=300, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        trees.fit(xtr, ytr - ridge.predict(xtr))
        return ridge.predict(xte) + trees.predict(xte)

    return run


def _torch_net(embed=True, seeds=3, epochs=40, hidden=(128, 64), dropout=0.15):
    """Feed-forward network; with `embed`, each course and prof gets a learned vector."""

    def run(kind, xtr, ytr, xte, rtr, rte):
        import torch

        torch.set_num_threads(THREADS)
        train_codes, test_codes = _codes(rtr, rte)
        sizes = [int(train_codes[:, index].max()) + 2 for index in range(train_codes.shape[1])]
        test_codes = np.where(test_codes < 0, np.array(sizes) - 1, test_codes)
        centre, scale = (float(ytr.mean()), float(ytr.std()) + 1e-9) if kind == "reg" else (0.0, 1.0)
        tensors = [torch.tensor(a, dtype=torch.float32) for a in (xtr, (ytr - centre) / scale, xte)]
        codes = [torch.tensor(a, dtype=torch.long) for a in (train_codes, test_codes)]
        total = np.zeros(len(xte))
        for seed in range(seeds):
            torch.manual_seed(seed)
            dims = [min(16, max(2, int(round(size**0.33)) + 1)) for size in sizes] if embed else []
            tables = torch.nn.ModuleList([torch.nn.Embedding(size, dim) for size, dim in zip(sizes, dims)])
            layers, width = [], xtr.shape[1] + sum(dims)
            for units in hidden:
                layers += [torch.nn.Linear(width, units), torch.nn.SiLU(), torch.nn.Dropout(dropout)]
                width = units
            body = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))

            def forward(x, c, drop_rate=0.0):
                parts = [x]
                for index, table in enumerate(tables):
                    column = c[:, index]
                    if drop_rate > 0:
                        # Hide some courses and profs in training, so unseen ones are handled.
                        hidden_rows = torch.rand(len(column)) < drop_rate
                        column = torch.where(hidden_rows, torch.tensor(sizes[index] - 1), column)
                    parts.append(table(column))
                return body(torch.cat(parts, dim=1)).squeeze(1)

            parameters = list(tables.parameters()) + list(body.parameters())
            optimiser = torch.optim.AdamW(parameters, lr=2e-3, weight_decay=1e-2)
            steps = epochs * (len(xtr) // 256 + 1)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=3e-3, total_steps=steps)
            loss_of = torch.nn.functional.mse_loss if kind == "reg" else torch.nn.functional.binary_cross_entropy_with_logits
            generator = torch.Generator().manual_seed(seed)
            for _ in range(epochs):
                body.train()
                order = torch.randperm(len(xtr), generator=generator)
                for start in range(0, len(order), 256):
                    batch = order[start : start + 256]
                    optimiser.zero_grad()
                    loss = loss_of(forward(tensors[0][batch], codes[0][batch], 0.15), tensors[1][batch])
                    loss.backward()
                    optimiser.step()
                    schedule.step()
            body.eval()
            with torch.no_grad():
                output = forward(tensors[2], codes[1]).numpy()
            total += output * scale + centre if kind == "reg" else 1.0 / (1.0 + np.exp(-output))
        return total / seeds

    return run


def _pipe(*steps_reg, clf=None):
    return _sk(lambda: pipeline.make_pipeline(*[step() for step in steps_reg]), lambda: pipeline.make_pipeline(*[step() for step in (clf or steps_reg)]))


def _tuned_hgb(trials=24):
    """Random search over tree settings, judged on the latest training term only."""

    def run(kind, xtr, ytr, xte, rtr, rte):
        terms = rtr["tidx"].to_numpy()
        last = terms.max()
        inner, outer = terms < last, terms == last
        generator = np.random.default_rng(0)
        best, best_score = None, np.inf
        if inner.sum() < 500:
            return _hgb()(kind, xtr, ytr, xte, rtr, rte)
        for _ in range(trials):
            settings = dict(
                max_depth=int(generator.integers(3, 9)), learning_rate=float(np.exp(generator.uniform(np.log(0.01), np.log(0.15)))),
                max_iter=int(generator.integers(150, 900)), min_samples_leaf=int(generator.integers(10, 120)),
                l2_regularization=float(np.exp(generator.uniform(np.log(0.1), np.log(30)))), max_features=float(generator.uniform(0.4, 1.0)), random_state=0,
            )
            predicted = _hgb(**settings)(kind, xtr[inner], ytr[inner], xtr[outer], None, None)
            if kind == "reg":
                value = float(np.mean(np.abs(predicted - ytr[outer])))
            else:
                clipped = np.clip(predicted, 1e-6, 1 - 1e-6)
                value = float(-np.mean(ytr[outer] * np.log(clipped) + (1 - ytr[outer]) * np.log(1 - clipped)))
            if value < best_score:
                best, best_score = settings, value
        return _hgb(**best)(kind, xtr, ytr, xte, rtr, rte)

    return run


LM = linear_model
LEARNERS = {
    # Linear family
    "ridge": _sk(lambda: LM.Ridge(alpha=300.0), lambda: LM.LogisticRegression(C=0.05, max_iter=3000)),
    "lasso": _sk(lambda: LM.LassoCV(cv=3, alphas=30), lambda: LM.LogisticRegression(C=0.05, l1_ratio=1.0, solver="saga", max_iter=2000)),
    "elastic_net": _sk(lambda: LM.ElasticNetCV(cv=3, l1_ratio=0.5, alphas=30), lambda: LM.LogisticRegression(C=0.05, l1_ratio=0.5, solver="saga", max_iter=2000)),
    "huber": _sk(lambda: LM.HuberRegressor(alpha=30.0, max_iter=500), lambda: LM.LogisticRegression(C=0.05, max_iter=3000)),
    "bayes_ridge": _sk(lambda: LM.BayesianRidge(), lambda: LM.LogisticRegression(C=0.05, max_iter=3000)),
    "ard": _sk(lambda: LM.ARDRegression(), lambda: LM.LogisticRegression(C=0.05, max_iter=3000)),
    "fixed_effects": _fixed_effects(),
    # Smooth non-linear
    "gam_splines": _pipe(lambda: preprocessing.SplineTransformer(n_knots=6, degree=3), lambda: LM.Ridge(alpha=30.0),
                         clf=(lambda: preprocessing.SplineTransformer(n_knots=6, degree=3), lambda: LM.LogisticRegression(C=0.05, max_iter=3000))),
    "kernel_rbf": _pipe(lambda: kernel_approximation.Nystroem(gamma=0.01, n_components=600, random_state=0), lambda: LM.Ridge(alpha=1.0),
                        clf=(lambda: kernel_approximation.Nystroem(gamma=0.01, n_components=600, random_state=0), lambda: LM.LogisticRegression(C=1.0, max_iter=3000))),
    "svm_rbf": _sk(lambda: svm.SVR(C=1.0, epsilon=0.05, gamma=0.01), lambda: svm.SVC(C=1.0, gamma=0.01, probability=True, random_state=0)),
    "knn": _sk(lambda: neighbors.KNeighborsRegressor(n_neighbors=25, weights="distance"), lambda: neighbors.KNeighborsClassifier(n_neighbors=40, weights="distance")),
    # Trees
    "random_forest": _sk(lambda: ensemble.RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.4, n_jobs=THREADS, random_state=0),
                         lambda: ensemble.RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features=0.4, n_jobs=THREADS, random_state=0)),
    "extra_trees": _sk(lambda: ensemble.ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4, max_features=0.5, n_jobs=THREADS, random_state=0),
                       lambda: ensemble.ExtraTreesClassifier(n_estimators=300, min_samples_leaf=4, max_features=0.5, n_jobs=THREADS, random_state=0)),
    "hgb": _hgb(),
    "hgb_tuned": _tuned_hgb(),
    "hgb_subsample": _hgb(max_features=0.6),
    "residual_boost": _residual_boost(),
    "lightgbm": _lgb(),
    "lightgbm_linear_leaves": _lgb(linear_tree=True, linear_lambda=10.0, n_estimators=300, num_leaves=12),
    "lightgbm_dart": _lgb(boosting_type="dart", n_estimators=400, learning_rate=0.08),
    "lightgbm_categories": _lgb(categorical=True, cat_smooth=30.0, min_data_per_group=30),
    "xgboost": _xgb(),
    "catboost": _cat(),
    "catboost_categories": _cat(categorical=True),
    # Neural networks
    "mlp": _sk(lambda: neural_network.MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0),
               lambda: neural_network.MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0)),
    "net_plain": _torch_net(embed=False),
    "net_embeddings": _torch_net(embed=True),
}
