# DeepHit training loop (k-fold CV)


fold_scores = []

tf.compat.v1.disable_eager_execution()
for i, (train_data, val_data, test_data) in enumerate(folds, start=1):

    x_train = train_data[feature_cols].to_numpy(dtype=np.float32)

    t_train = train_data[["time"]].to_numpy(dtype=np.float32)

    k_train = train_data[["status"]].to_numpy(dtype=np.float32)

    x_val = val_data[feature_cols].to_numpy(dtype=np.float32)

    t_val = val_data[["time"]].to_numpy(dtype=np.float32)

    k_val = val_data[["status"]].to_numpy(dtype=np.float32)

    m1_train = dh.impt_f_get_fc_mask2(
        t_train, k_train, num_event, num_category)

    m2_train = dh.impt_f_get_fc_mask3(t_train, -1, num_category)

    if hasattr(tf, "compat") and hasattr(tf.compat.v1, "reset_default_graph"):

        tf.compat.v1.reset_default_graph()

        session_cls = tf.compat.v1.Session

    else:

        tf.reset_default_graph()

        session_cls = tf.Session

    with session_cls() as sess:

        model = dh.Model_DeepHit(
            sess, f"model_fold_{i}", input_dims, network_settings)

        if hasattr(tf, "compat") and hasattr(tf.compat.v1, "global_variables_initializer"):

            sess.run(tf.compat.v1.global_variables_initializer())

        else:

            sess.run(tf.global_variables_initializer())

        running_loss = 0.0

        for itr in range(train_cfg["iteration"]):

            x_mb, k_mb, t_mb, m1_mb, m2_mb = dh.f_get_minibatch(

                train_cfg["mb_size"], x_train, k_train, t_train, m1_train, m2_train

            )

            _, loss = model.train(

                (x_mb, k_mb, t_mb),

                (m1_mb, m2_mb),

                (train_cfg["alpha"], train_cfg["beta"], train_cfg["gamma"]),

                train_cfg["keep_prob"],

                train_cfg["lr_train"],

            )

            running_loss += float(loss)

            if (itr + 1) % 500 == 0:

                print(
                    f"Fold {i} | Iter {itr + 1} | Avg Loss: {running_loss / 500:.4f}")

                running_loss = 0.0

        pred_val = model.predict(x_val)

        eval_horizon = int(np.percentile(t_train, 50))

        eval_horizon = min(eval_horizon, num_category - 1)

        risk_val = np.sum(pred_val[:, 0, : (eval_horizon + 1)], axis=1)

        ctd = dh.weighted_c_index(

            t_train.reshape(-1),

            (k_train.reshape(-1) == 1).astype(int),

            risk_val,

            t_val.reshape(-1),

            (k_val.reshape(-1) == 1).astype(int),

            eval_horizon,

        )

        fold_scores.append(ctd)

        print(
            f"Fold {i} | Validation weighted c-index@{eval_horizon}: {ctd:.4f}")


print("\nMean validation weighted c-index:", float(np.mean(fold_scores)))
