"""
Housing Price - Linear Regression from Scratch.
Mojo 0.26+ compatible. No external libraries needed.
"""

from std.math import sqrt


# ── Constants ────────────────────────────────────────────────────────────────
comptime NUM_FEATURES  = 12
comptime TRAIN_SIZE    = 436     # ~80% of 546
comptime LEARNING_RATE = 0.01
comptime EPOCHS        = 1000


# ── Struct for returning weights + bias from train() ─────────────────────────
struct TrainResult:
    var weights: List[Float64]
    var bias: Float64

    fn __init__(out self, owned weights: List[Float64], bias: Float64):
        self.weights = weights^          # move, not copy
        self.bias = bias


# ── String / Byte Helpers ─────────────────────────────────────────────────────

fn str_eq(a: String, b: String) -> Bool:
    if len(a) != len(b):
        return False
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    for i in range(len(ab)):
        if ab[i] != bb[i]:
            return False
    return True


fn is_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57   # '0'..'9'


fn is_cr_or_lf(b: UInt8) -> Bool:
    return b == 10 or b == 13    # '\n' or '\r'


fn parse_float(s: String) -> Float64:
    """Parse a non-negative integer string to Float64."""
    var result: Float64 = 0.0
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if is_digit(b):
            result = result * 10.0 + Float64(Int(b) - 48)
    return result


fn split_csv_line(line: String) -> List[String]:
    """Split a CSV line by commas, skip CR/LF bytes."""
    var fields  = List[String]()
    var current = String("")
    var bytes   = line.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == 44:                      # ','
            fields.append(current)
            current = String("")
        elif not is_cr_or_lf(b):
            current += chr(Int(b))
    if len(current) > 0:
        fields.append(current)
    return fields


fn encode_yesno(s: String) -> Float64:
    if str_eq(s, "yes"):
        return 1.0
    return 0.0


fn encode_furnishing(s: String) -> Float64:
    if str_eq(s, "furnished"):
        return 2.0
    if str_eq(s, "semi-furnished"):
        return 1.0
    return 0.0


# ── Statistics ────────────────────────────────────────────────────────────────

fn compute_mean(data: List[Float64]) -> Float64:
    var s: Float64 = 0.0
    for i in range(len(data)):
        s += data[i]
    return s / Float64(len(data))


fn compute_std(data: List[Float64], mean: Float64) -> Float64:
    var s: Float64 = 0.0
    for i in range(len(data)):
        var d = data[i] - mean
        s += d * d
    return sqrt(s / Float64(len(data)))


# ── Gradient Descent ──────────────────────────────────────────────────────────

fn train(X: List[List[Float64]], y: List[Float64], n: Int) -> TrainResult:
    var weights = List[Float64]()
    for _ in range(NUM_FEATURES):
        weights.append(0.0)
    var bias: Float64 = 0.0
    var inv_n = 1.0 / Float64(n)

    for epoch in range(EPOCHS):
        var total_loss: Float64 = 0.0
        var grad_w = List[Float64]()
        for _ in range(NUM_FEATURES):
            grad_w.append(0.0)
        var grad_b: Float64 = 0.0

        for i in range(n):
            var pred = bias
            for j in range(NUM_FEATURES):
                pred += weights[j] * X[i][j]
            var err = pred - y[i]
            total_loss += err * err
            for j in range(NUM_FEATURES):
                grad_w[j] += err * X[i][j]
            grad_b += err

        for j in range(NUM_FEATURES):
            grad_w[j] *= inv_n
            weights[j] -= LEARNING_RATE * grad_w[j]
        bias -= LEARNING_RATE * grad_b * inv_n

        if epoch % 100 == 0:
            print("Epoch", epoch, "| MSE:", total_loss * inv_n)

    return TrainResult(weights^, bias)


fn predict_row(row: List[Float64], weights: List[Float64], bias: Float64) -> Float64:
    var result = bias
    for j in range(NUM_FEATURES):
        result += weights[j] * row[j]
    return result


# ── Metrics ───────────────────────────────────────────────────────────────────

fn r2_score(y_true: List[Float64], y_pred: List[Float64], n: Int) -> Float64:
    var mean_y: Float64 = 0.0
    for i in range(n):
        mean_y += y_true[i]
    mean_y /= Float64(n)
    var ss_res: Float64 = 0.0
    var ss_tot: Float64 = 0.0
    for i in range(n):
        var dr = y_true[i] - y_pred[i]
        var dt = y_true[i] - mean_y
        ss_res += dr * dr
        ss_tot += dt * dt
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


fn calc_mae(y_true: List[Float64], y_pred: List[Float64], n: Int) -> Float64:
    var s: Float64 = 0.0
    for i in range(n):
        var d = y_true[i] - y_pred[i]
        s += d if d >= 0.0 else -d
    return s / Float64(n)


fn calc_rmse(y_true: List[Float64], y_pred: List[Float64], n: Int) -> Float64:
    var s: Float64 = 0.0
    for i in range(n):
        var d = y_true[i] - y_pred[i]
        s += d * d
    return sqrt(s / Float64(n))


# ── Main ──────────────────────────────────────────────────────────────────────

fn main() raises:
    print("=== Housing Price Linear Regression (Mojo 0.26) ===\n")

    # ── Read file ─────────────────────────────────────────
    var file    = open("Housing.csv", "r")
    var content = file.read()
    file.close()

    # Split content into lines using as_bytes()
    var lines   = List[String]()
    var cur     = String("")
    var cbytes  = content.as_bytes()
    for i in range(len(cbytes)):
        var b = cbytes[i]
        if b == 10:              # '\n'
            if len(cur) > 0:
                lines.append(cur)
            cur = String("")
        elif b != 13:            # skip '\r'
            cur += chr(Int(b))
    if len(cur) > 0:
        lines.append(cur)

    print("Lines (incl. header):", len(lines))

    # ── Parse rows ────────────────────────────────────────
    var X_raw = List[List[Float64]]()
    var y_raw = List[Float64]()

    for i in range(1, len(lines)):   # skip header
        var f = split_csv_line(lines[i])
        if len(f) < 13:
            continue

        var row = List[Float64]()
        row.append(parse_float(f[1]))        # area
        row.append(parse_float(f[2]))        # bedrooms
        row.append(parse_float(f[3]))        # bathrooms
        row.append(parse_float(f[4]))        # stories
        row.append(encode_yesno(f[5]))       # mainroad
        row.append(encode_yesno(f[6]))       # guestroom
        row.append(encode_yesno(f[7]))       # basement
        row.append(encode_yesno(f[8]))       # hotwaterheating
        row.append(encode_yesno(f[9]))       # airconditioning
        row.append(parse_float(f[10]))       # parking
        row.append(encode_yesno(f[11]))      # prefarea
        row.append(encode_furnishing(f[12])) # furnishingstatus

        X_raw.append(row)
        y_raw.append(parse_float(f[0]))      # price

    var total = len(y_raw)
    print("Parsed rows:", total)

    # ── Z-score normalize features ────────────────────────
    var col_means = List[Float64]()
    var col_stds  = List[Float64]()

    for j in range(NUM_FEATURES):
        var col = List[Float64]()
        for i in range(total):
            col.append(X_raw[i][j])
        var m = compute_mean(col)
        var s = compute_std(col, m)
        col_means.append(m)
        col_stds.append(s if s > 0.0 else 1.0)

    var y_mean    = compute_mean(y_raw)
    var y_std_val = compute_std(y_raw, y_mean)
    if y_std_val == 0.0:
        y_std_val = 1.0

    var X_norm = List[List[Float64]]()
    var y_norm = List[Float64]()

    for i in range(total):
        var row = List[Float64]()
        for j in range(NUM_FEATURES):
            row.append((X_raw[i][j] - col_means[j]) / col_stds[j])
        X_norm.append(row)
        y_norm.append((y_raw[i] - y_mean) / y_std_val)

    # ── Train / test split ────────────────────────────────
    var X_train = List[List[Float64]]()
    var y_train = List[Float64]()
    var X_test  = List[List[Float64]]()
    var y_test  = List[Float64]()

    for i in range(total):
        if i < TRAIN_SIZE:
            X_train.append(X_norm[i])
            y_train.append(y_norm[i])
        else:
            X_test.append(X_norm[i])
            y_test.append(y_norm[i])

    print("Train:", len(y_train), "| Test:", len(y_test))
    print("\n── Training ─────────────────────────────────────────")

    # ── Train ─────────────────────────────────────────────
    var result  = train(X_train, y_train, len(y_train))
    var weights = result.weights
    var bias    = result.bias

    # ── Evaluate ──────────────────────────────────────────
    var y_pred_real = List[Float64]()
    var y_true_real = List[Float64]()
    var n_test = len(y_test)

    for i in range(n_test):
        var p = predict_row(X_test[i], weights, bias)
        y_pred_real.append(p * y_std_val + y_mean)
        y_true_real.append(y_test[i] * y_std_val + y_mean)

    print("\n── Model Performance ────────────────────────────────")
    print("R²  :", r2_score(y_true_real, y_pred_real, n_test))
    print("MAE :", calc_mae(y_true_real, y_pred_real, n_test))
    print("RMSE:", calc_rmse(y_true_real, y_pred_real, n_test))

    # ── Sample predictions ────────────────────────────────
    print("\n── Sample Predictions (first 5 test rows) ──────────")
    print("  Actual          | Predicted")
    print("  ─────────────────────────────")
    for i in range(5):
        print(" ", y_true_real[i], "|", y_pred_real[i])

    # ── Weights ───────────────────────────────────────────
    var names = List[String]()
    names.append("area")
    names.append("bedrooms")
    names.append("bathrooms")
    names.append("stories")
    names.append("mainroad")
    names.append("guestroom")
    names.append("basement")
    names.append("hotwaterheating")
    names.append("airconditioning")
    names.append("parking")
    names.append("prefarea")
    names.append("furnishingstatus")

    print("\n── Feature Weights ──────────────────────────────────")
    for j in range(NUM_FEATURES):
        print(" ", names[j], ":", weights[j])
    print("  bias:", bias)
    print("\nDone!")