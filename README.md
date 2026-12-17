# ctMAOS
ctMAOS is a neural network trained on your local data, 100% offline, so basically your little stalkerware.
# CtMAOS — On-Device Neural Habit & Session Duration Predictor for Android

> **🤖 AI-ASSISTED SETUP & FILE REPLACEMENT NOTICE (READ FIRST):**  
> **Do not manually hunt through every file if you don't want to.** Copy and paste **this entire `README.md`** into any AI assistant (Gemini, ChatGPT, Claude, etc.) and say:  
> *"Read this entire README and help me replace all placeholders (`com.yourname.ctmaos`, folder paths, and signing key), save each file into the right directory, train the starter model, and compile the `CtMAOS.apk`."*  
> Every line of code and build command required to assemble the app from scratch is included right here.

---

## Mandatory Placeholder Replacement Checklist

Before compiling or publishing your fork, replace these placeholders (or ask your AI to do it automatically):

| Placeholder / Target | Where It Appears | What to Replace It With |
| :--- | :--- | :--- |
| `com.yourname.ctmaos` | `AndroidManifest.xml`, `HabitEngine.java`, `UnlockReceiver.java`, `MainActivity.java`, and folder path `src/com/yourname/ctmaos/` | Your own unique Java package ID (e.g., `com.alex.ctmaos`). Keep the folder path and `package ...;` declarations 100% identical. |
| `~/CtMAOSApp` | Termux shell commands | Any working folder path on your device or workstation. |
| `/sdcard/Download/CtMAOS.apk` | Termux build & copy command | Your phone's actual Download directory (or `/storage/<YOUR-SD-UUID>/Download/CtMAOS.apk` if using an external SD card). |
| `debug.keystore` (`pass:android`) | `apksigner` command | Generate your own local keystore via `keytool` so future APK updates preserve `/data/data/<package>/files/`. |
| `DEFAULT_CLASSES` in `train_ctmaos.py` | Python training script | Optional—leave as-is and CtMAOS will automatically claim slots for your real installed apps on first launch, or pre-fill your own package IDs. |

**Privacy & Permissions Notice:**
* Requires Android **`Usage Access` (`PACKAGE_USAGE_STATS`)** to read foreground app transitions (`UsageEvents`).
* **100% Offline:** Zero internet permissions exist in `AndroidManifest.xml`. All weights, history logs, and daily statistics stay inside `/data/data/<your-package>/files/` unless you explicitly tap **`EXPORT DATA`**.

---

## How the Engine Works

CtMAOS is an offline, zero-dependency Android app that predicts **which app you are about to open** and **how long your session will last** every time you unlock your phone—updating its own neural network weights on-device in ~3 milliseconds after every session.

### Neural Network Architecture (`26 → 48 → 24 → [20 Apps + Duration]`)
* **26-Dimensional Context Vector (`x`):**
  * `x[0], x[1]`: $\sin / \cos$ of cyclical time-of-day ($24\text{h}$ clock).
  * `x[2], x[3]`: $\sin / \cos$ of cyclical day-of-week ($7\text{d}$ cycle).
  * `x[4]`: $\ln(1 + \text{lock\_gap\_minutes})$ (clamped to $720\text{m}$).
  * `x[5]`: $\ln(1 + \text{prev\_session\_minutes})$.
  * `x[6..25]`: One-hot encoding of the previous user app.
* **Shared Trunk:** Two fully connected ReLU layers (`26 → 48` and `48 → 24`).
* **Dual Output Heads:**
  * **App Classifier (`24 → 20`):** Masked Softmax over 20 app slots (`__free_X__` unused neurons are masked to `-1e9` pre-softmax).
  * **Duration Head (`24 → 1`):** $\text{Softplus}(z)$ predicting $\ln(1 + \text{minutes})$, inverted via $\max(0.2, \text{expm1}(\text{softplus}(z)))$.

### Core Features
* **Dynamic Session-Length Priority Ratio (No Hardcoded 40/60 Rule):**
  Credit between the first-opened app and total dwell time scales smoothly with session length $t_{\text{min}}$:
  $$w_{\text{open}} = 0.20 + 0.55 \cdot e^{-\max(0.1,\, t_{\text{min}}) / 4.0}, \qquad w_{\text{dwell}} = 1.0 - w_{\text{open}}$$
  Quick 30-second glances allocate ~**70% opener / 30% dwell**; deep 15–30 minute sessions shift to ~**20% opener / 80% dwell**.
* **Self-Expanding 20-Class Adaptive Vocabulary:** Unclaimed `__free_X__` slots automatically claim newly launched apps on-device without losing trained weights.
* **Android `PackageManager` Labels & Noise Filtering:** Resolves real display names via `PackageManager.getApplicationLabel()` and filters out transient system/installer popups (`systemui`, `launcher`, `packageinstaller`, `photopicker`, `permissioncontroller`, `securitycenter`, `gameradar`, `incallui`, `vending`).
* **Three-Tab Material-Dark UI:** `NOW` (radial gauge + Top 3 bars), `STATS & CALENDAR` (monthly ledger, accuracy curve, hour histogram, `RETRAIN HISTORY`, `EXPORT DATA`), and `HISTORY` (`ALL`/`HITS`/`MISSES`/`TODAY`, duration estimate shifts, per-app `OPENED` vs `NOT OPENED` breakdown at `0.1%` precision, and `SHOW ALL / SHOW LESS` toggle).

---

## Step 1: Model Training & Export (`train_ctmaos.py`)

Run `python3 train_ctmaos.py --json-out ~/CtMAOSApp/assets/habit_bundle.json --onnx-out ~/CtMAOSApp/ctmaos_model.onnx` after installing `torch`, `numpy`, and `onnx`.  
*(To retrain from exported logs, pass `--backup-dir /sdcard/Download/CtMAOS_Backup`.)*

```python
#!/usr/bin/env python3
"""
CtMAOS — Neural Habit Predictor Training & Export Pipeline
Exports:
  1. habit_bundle.json  -> Flattened weights & 20-class adaptive vocabulary for Android HabitEngine.java
  2. ctmaos_model.onnx  -> Standard ONNX graph with dynamic batch axis
"""

import argparse
import json
import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

MAX_CLASSES = 20
IN_DIM = 6 + MAX_CLASSES

DEFAULT_CLASSES = [
    "com.whatsapp",
    "com.instagram.android",
    "com.google.android.youtube",
    "com.android.chrome",
    "com.google.android.apps.bard",
    "com.google.android.googlequicksearchbox",
    "com.openai.chatgpt",
    "com.termux",
    "__free_8__",
    "__free_9__",
    "__free_10__",
    "__free_11__",
    "__free_12__",
    "__free_13__",
    "__free_14__",
    "__free_15__",
    "__free_16__",
    "__free_17__",
    "__free_18__",
    "other",
]


class CtMAOSNet(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, num_classes: int = MAX_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 48)
        self.fc2 = nn.Linear(48, 24)
        self.dur_head = nn.Linear(24, 1)
        self.app_head = nn.Linear(24, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        dur_log = F.softplus(self.dur_head(h2)).squeeze(-1)
        app_logits = self.app_head(h2)
        return app_logits, dur_log


def build_feature_vector(
    hour_float: float,
    day_of_week_mon0: int,
    gap_min: float,
    prev_dur_min: float,
    prev_app_idx: int,
    num_classes: int = MAX_CLASSES,
) -> np.ndarray:
    x = np.zeros(6 + num_classes, dtype=np.float32)
    hr_rad = 2.0 * math.pi * (hour_float / 24.0)
    dw_rad = 2.0 * math.pi * ((day_of_week_mon0 % 7) / 7.0)
    x[0] = math.sin(hr_rad)
    x[1] = math.cos(hr_rad)
    x[2] = math.sin(dw_rad)
    x[3] = math.cos(dw_rad)
    x[4] = math.log1p(min(720.0, max(0.0, gap_min)))
    x[5] = math.log1p(min(180.0, max(0.05, prev_dur_min)))
    if 0 <= prev_app_idx < num_classes:
        x[6 + prev_app_idx] = 1.0
    return x


def generate_synthetic_dataset(
    classes: List[str], num_samples: int = 4000, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    np.random.seed(seed)
    idx_map = {c: i for i, c in enumerate(classes)}
    active_indices = [i for i, c in enumerate(classes) if not c.startswith("__free_")]

    X_list, Y_app_list, Y_dur_list = [], [], []
    prev_idx = idx_map["other"]

    for _ in range(num_samples):
        hour = rng.uniform(0.0, 24.0)
        dow = rng.randint(0, 6)
        gap = rng.expovariate(1.0 / 25.0)
        prev_dur = rng.expovariate(1.0 / 4.0)

        weights = {i: 0.05 for i in active_indices}
        if 6.0 <= hour < 10.0:
            weights[idx_map["com.whatsapp"]] = 0.45
            weights[idx_map["com.android.chrome"]] = 0.25
            dur_base = 2.0
        elif 10.0 <= hour < 18.0:
            weights[idx_map["com.android.chrome"]] = 0.30
            weights[idx_map["com.termux"]] = 0.25
            weights[idx_map["com.openai.chatgpt"]] = 0.20
            weights[idx_map["com.google.android.apps.bard"]] = 0.15
            dur_base = 6.5
        elif 18.0 <= hour < 22.5:
            weights[idx_map["com.google.android.youtube"]] = 0.38
            weights[idx_map["com.instagram.android"]] = 0.32
            weights[idx_map["com.whatsapp"]] = 0.18
            dur_base = 12.0
        else:
            weights[idx_map["com.instagram.android"]] = 0.35
            weights[idx_map["com.google.android.youtube"]] = 0.35
            weights[idx_map["com.whatsapp"]] = 0.20
            dur_base = 8.0

        if prev_idx in weights:
            weights[prev_idx] *= 1.35

        total_w = sum(weights.values())
        probs = [weights[i] / total_w for i in active_indices]
        chosen_idx = rng.choices(active_indices, weights=probs, k=1)[0]

        actual_min = max(0.2, rng.lognormvariate(math.log(dur_base), 0.55))
        w_open = 0.20 + 0.55 * math.exp(-actual_min / 4.0)
        w_dwell = 1.0 - w_open

        target_dist = np.zeros(len(classes), dtype=np.float32)
        target_dist[chosen_idx] += w_open + w_dwell * 0.85
        secondary_idx = rng.choices(active_indices, weights=probs, k=1)[0]
        target_dist[secondary_idx] += w_dwell * 0.15

        X_list.append(build_feature_vector(hour, dow, gap, prev_dur, prev_idx, len(classes)))
        Y_app_list.append(target_dist)
        Y_dur_list.append(math.log1p(min(180.0, actual_min)))
        prev_idx = chosen_idx

    return np.stack(X_list), np.stack(Y_app_list), np.array(Y_dur_list, dtype=np.float32)


def load_from_backup(backup_dir: str) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    with open(os.path.join(backup_dir, "learned_bundle.json"), "r", encoding="utf-8") as f:
        bundle = json.load(f)
    with open(os.path.join(backup_dir, "history.json"), "r", encoding="utf-8") as f:
        history = json.load(f)

    classes = bundle["classes"]
    while len(classes) < MAX_CLASSES:
        classes.insert(len(classes) - 1, f"__free_{len(classes) - 1}__")
    classes = classes[:MAX_CLASSES]
    idx_map = {c: i for i, c in enumerate(classes)}

    X_list, Y_app_list, Y_dur_list = [], [], []
    for item in history:
        if not item.get("evaluated") or "x_vec" not in item or "dwell_map" not in item:
            continue
        raw_x = item["x_vec"]
        x = np.zeros(IN_DIM, dtype=np.float32)
        copy_len = min(len(raw_x) - 1, IN_DIM - 1)
        x[:copy_len] = raw_x[:copy_len]
        x[IN_DIM - 1] = raw_x[-1]

        t_min = float(item.get("actual_min_f", 1.0))
        f_pkg = item.get("first_pkg", "other")
        dwell_map: Dict[str, float] = item["dwell_map"]
        tot_dwell = sum(dwell_map.values())

        td = np.zeros(MAX_CLASSES, dtype=np.float32)
        if tot_dwell > 0:
            w_open = 0.20 + 0.55 * math.exp(-max(0.1, t_min) / 4.0)
            w_dwell = 1.0 - w_open
            td[idx_map.get(f_pkg, MAX_CLASSES - 1)] += w_open
            for pkg, ms in dwell_map.items():
                td[idx_map.get(pkg, MAX_CLASSES - 1)] += w_dwell * (float(ms) / tot_dwell)
        else:
            td[MAX_CLASSES - 1] = 1.0

        X_list.append(x)
        Y_app_list.append(td)
        Y_dur_list.append(math.log1p(min(180.0, max(0.1, t_min))))

    if not X_list:
        raise ValueError("No evaluated sessions with x_vec found in history.json.")
    return classes, np.stack(X_list), np.stack(Y_app_list), np.array(Y_dur_list, dtype=np.float32)


def export_bundle_and_onnx(model: CtMAOSNet, classes: List[str], json_out: str, onnx_out: str) -> None:
    model.eval()
    free_mask = torch.tensor([1.0 if c.startswith("__free_") else 0.0 for c in classes], dtype=torch.bool)
    with torch.no_grad():
        W1 = model.fc1.weight.T.contiguous().flatten().tolist()
        b1 = model.fc1.bias.contiguous().flatten().tolist()
        W2 = model.fc2.weight.T.contiguous().flatten().tolist()
        b2 = model.fc2.bias.contiguous().flatten().tolist()
        W_dur = model.dur_head.weight.contiguous().flatten().tolist()
        b_dur = model.dur_head.bias.contiguous().flatten().tolist()
        Wa_tensor = model.app_head.weight.T.contiguous().clone()
        ba_tensor = model.app_head.bias.contiguous().clone()
        ba_tensor[free_mask] = -12.0
        W_app = Wa_tensor.flatten().tolist()
        b_app = ba_tensor.flatten().tolist()

    bundle = {
        "in_dim": IN_DIM,
        "num_classes": MAX_CLASSES,
        "classes": classes,
        "online_updates": 0,
        "weights": {
            "W1": W1, "b1": b1, "W2": W2, "b2": b2,
            "W_dur": W_dur, "b_dur": b_dur, "W_app": W_app, "b_app": b_app,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    dummy_x = torch.randn(1, IN_DIM, dtype=torch.float32)
    torch.onnx.export(
        model, dummy_x, onnx_out,
        input_names=["context_features"],
        output_names=["app_logits", "dur_log"],
        dynamic_axes={"context_features": {0: "batch_size"}, "app_logits": {0: "batch_size"}, "dur_log": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"[OK] Exported Android JSON weights -> {json_out}")
    print(f"[OK] Exported ONNX graph          -> {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Train & export CtMAOS habit predictor.")
    parser.add_argument("--backup-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--json-out", type=str, default="assets/habit_bundle.json")
    parser.add_argument("--onnx-out", type=str, default="ctmaos_model.onnx")
    args = parser.parse_args()

    if args.backup_dir and os.path.isdir(args.backup_dir):
        classes, X, Y_app, Y_dur = load_from_backup(args.backup_dir)
    else:
        classes = list(DEFAULT_CLASSES)
        X, Y_app, Y_dur = generate_synthetic_dataset(classes, num_samples=4000)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(Y_app), torch.from_numpy(Y_dur)),
        batch_size=args.batch_size, shuffle=True,
    )
    model = CtMAOSNet(in_dim=IN_DIM, num_classes=MAX_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    free_mask = torch.tensor([1.0 if c.startswith("__free_") else 0.0 for c in classes], dtype=torch.bool)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by_app, by_dur in loader:
            optimizer.zero_grad()
            logits, pred_dur = model(bx)
            logits = logits.masked_fill(free_mask.unsqueeze(0), -1e9)
            loss = -(by_app * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean() + 0.35 * F.mse_loss(pred_dur, by_dur)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {total_loss / len(X):.4f}")

    export_bundle_and_onnx(model, classes, args.json_out, args.onnx_out)


if __name__ == "__main__":
    main()
```
## Step 2: Core Android Files

> **Reminder:** Replace `com.yourname.ctmaos` in all files below (and the `src/com/yourname/ctmaos/` folder path) with your own package name.

### 1. `AndroidManifest.xml`
```xml
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="[http://schemas.android.com/apk/res/android](http://schemas.android.com/apk/res/android)"
    xmlns:tools="[http://schemas.android.com/tools](http://schemas.android.com/tools)"
    package="com.yourname.ctmaos"
    android:versionCode="1"
    android:versionName="1.0">

    <uses-sdk android:minSdkVersion="26" android:targetSdkVersion="34" />
    <uses-permission android:name="android.permission.PACKAGE_USAGE_STATS" tools:ignore="ProtectedPermissions" />
    <uses-permission android:name="android.permission.QUERY_ALL_PACKAGES" tools:ignore="QueryAllPackagesPermission" />

    <application
        android:allowBackup="true"
        android:label="CtMAOS"
        android:theme="@android:style/Theme.Material.NoActionBar">

        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:screenOrientation="portrait">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>

        <receiver
            android:name=".UnlockReceiver"
            android:enabled="true"
            android:exported="true">
            <intent-filter>
                <action android:name="android.intent.action.USER_PRESENT" />
            </intent-filter>
        </receiver>
    </application>
</manifest>
```

### 2. `src/com/yourname/ctmaos/UnlockReceiver.java`
```java
package com.yourname.ctmaos;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

public class UnlockReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(final Context context, Intent intent) {
        if (intent == null || !Intent.ACTION_USER_PRESENT.equals(intent.getAction())) return;
        final PendingResult pending = goAsync();
        new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    HabitEngine.Prediction p = HabitEngine.runPrediction(context);
                    HabitEngine.recordUnlockAndLearn(context, p);
                } catch (Exception ignored) {
                } finally {
                    pending.finish();
                }
            }
        }).start();
    }
}
```

### 3. `src/com/yourname/ctmaos/HabitEngine.java`
```java
package com.yourname.ctmaos;

import android.app.usage.UsageEvents;
import android.app.usage.UsageStatsManager;
import android.content.Context;
import android.content.pm.PackageManager;
import android.os.Environment;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Calendar;
import java.util.Comparator;
import java.util.Date;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class HabitEngine {
    private static final int MAX_CLASSES = 20;
    private static Context appCtx;
    private static final Map<String, String> labelCache = new HashMap<>();

    public static class TargetItem {
        public final String name;
        public final int pct;
        public TargetItem(String n, int p) { name = n; pct = p; }
    }

    public static class Prediction {
        public final String topAppName, prevAppName;
        public final int topProbPct;
        public final float estMinutes, gapMinutes;
        public final List<TargetItem> top3;
        public final float[] inputVec;

        public Prediction(String n, int p, float em, float g, String pn, List<TargetItem> t3, float[] x) {
            topAppName = n; topProbPct = p; estMinutes = em; gapMinutes = g; prevAppName = pn; top3 = t3; inputVec = x;
        }
    }

    public static boolean isUserApp(String p) {
        if (p == null || p.equals("android") || p.equals("com.yourname.ctmaos")) return false;
        String l = p.toLowerCase(Locale.US);
        String[] skip = {
            "systemui", "launcher", "miui.home", "packageinstaller", "photopicker", "providers.media",
            "permissioncontroller", "securitycenter", "gameradar", "incallui", "vending", "captiveportallogin",
            "inputmethod", "documentsui", "keychain", "miui.daemon", "xiaomi.joyose"
        };
        for (String s : skip) if (l.contains(s)) return false;
        return true;
    }

    public static String friendlyName(String p) {
        if (p == null || p.equals("other") || p.equals("none")) return "Other";
        if (p.startsWith("__free_")) return "Unused Slot";
        Map<String, String> m = new HashMap<>();
        m.put("com.google.android.apps.bard", "Gemini");
        m.put("com.google.android.googlequicksearchbox", "Google");
        m.put("com.whatsapp", "WhatsApp");
        m.put("com.instagram.android", "Instagram");
        m.put("com.openai.chatgpt", "ChatGPT");
        m.put("com.android.chrome", "Chrome");
        m.put("com.termux", "Termux");
        m.put("com.mi.android.globalFileexplorer", "File Manager");
        if (m.containsKey(p)) return m.get(p);
        if (labelCache.containsKey(p)) return labelCache.get(p);
        if (appCtx != null) {
            try {
                PackageManager pm = appCtx.getPackageManager();
                CharSequence lbl = pm.getApplicationLabel(pm.getApplicationInfo(p, 0));
                if (lbl != null && lbl.length() > 0) {
                    String res = lbl.toString();
                    labelCache.put(p, res);
                    return res;
                }
            } catch (Exception ignored) {}
        }
        String[] s = p.split("\\.");
        String t = s[s.length - 1];
        if (t.equals("android") && s.length >= 2) t = s[s.length - 2];
        return t.substring(0, 1).toUpperCase(Locale.US) + t.substring(1);
    }

    public static float softplus(float z) { return z > 20f ? z : (float) Math.log1p(Math.exp(z)); }
    public static float sigmoid(float z) { return 1f / (1f + (float) Math.exp(-Math.max(-20f, Math.min(20f, z)))); }

    private static float[] toF(JSONArray a) throws Exception {
        float[] o = new float[a.length()];
        for (int i = 0; i < a.length(); i++) o[i] = (float) a.getDouble(i);
        return o;
    }

    private static JSONArray toJ(float[] a) throws Exception {
        JSONArray j = new JSONArray();
        for (float v : a) j.put((double) v);
        return j;
    }

    private static void addDwell(Map<String, Long> m, String k, long v) {
        m.put(k, (m.containsKey(k) ? m.get(k) : 0L) + v);
    }

    private static String joinChain(List<String> l) {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < l.size(); i++) {
            if (i > 0) b.append(" → ");
            b.append(l.get(i));
        }
        return b.toString();
    }

    private static JSONObject migrateBundle(JSONObject r) throws Exception {
        int oldNC = r.getInt("num_classes"), oldInD = r.getInt("in_dim");
        if (oldNC >= MAX_CLASSES) return r;
        int newNC = MAX_CLASSES, newInD = 6 + newNC;
        JSONArray oldCls = r.getJSONArray("classes"), newCls = new JSONArray();
        boolean[] freed = new boolean[oldNC];
        for (int i = 0; i < oldNC - 1; i++) {
            String pkg = oldCls.getString(i);
            if (!isUserApp(pkg)) { freed[i] = true; newCls.put("__free_" + i + "__"); }
            else newCls.put(pkg);
        }
        for (int i = oldNC - 1; i < newNC - 1; i++) newCls.put("__free_" + i + "__");
        newCls.put("other");

        JSONObject w = r.getJSONObject("weights");
        float[] oldW1 = toF(w.getJSONArray("W1")), oldWa = toF(w.getJSONArray("W_app")), oldBa = toF(w.getJSONArray("b_app"));
        float[] newW1 = new float[newInD * 48], newWa = new float[24 * newNC], newBa = new float[newNC];

        for (int rIdx = 0; rIdx < 6; rIdx++)
            for (int j = 0; j < 48; j++) newW1[rIdx * 48 + j] = oldW1[rIdx * 48 + j];

        for (int i = 0; i < oldNC - 1; i++) {
            if (!freed[i]) {
                for (int j = 0; j < 48; j++) newW1[(6 + i) * 48 + j] = oldW1[(6 + i) * 48 + j];
                for (int h = 0; h < 24; h++) newWa[h * newNC + i] = oldWa[h * oldNC + i];
                newBa[i] = oldBa[i];
            } else {
                newBa[i] = -12.0f;
            }
        }
        for (int i = oldNC - 1; i < newNC - 1; i++) newBa[i] = -12.0f;
        for (int j = 0; j < 48; j++) newW1[(6 + newNC - 1) * 48 + j] = oldW1[(6 + oldNC - 1) * 48 + j];
        for (int h = 0; h < 24; h++) newWa[h * newNC + (newNC - 1)] = oldWa[h * oldNC + (oldNC - 1)];
        newBa[newNC - 1] = oldBa[oldNC - 1];

        w.put("W1", toJ(newW1)); w.put("W_app", toJ(newWa)); w.put("b_app", toJ(newBa));
        r.put("in_dim", newInD); r.put("num_classes", newNC); r.put("classes", newCls); r.put("weights", w);
        return r;
    }

    public static JSONObject loadBundle(Context c) throws Exception {
        if (c != null) appCtx = c.getApplicationContext();
        File f = new File(c.getFilesDir(), "learned_bundle.json");
        JSONObject o;
        if (f.exists() && f.length() > 100) {
            FileInputStream i = new FileInputStream(f);
            byte[] b = new byte[(int) f.length()];
            i.read(b); i.close();
            o = new JSONObject(new String(b, StandardCharsets.UTF_8));
        } else {
            InputStream is = c.getAssets().open("habit_bundle.json");
            byte[] b = new byte[is.available()];
            int r = 0;
            while (r < b.length) { int n = is.read(b, r, b.length - r); if (n < 0) break; r += n; }
            is.close();
            o = new JSONObject(new String(b, StandardCharsets.UTF_8));
            o.put("online_updates", 0);
        }
        if (o.getInt("num_classes") < MAX_CLASSES) { o = migrateBundle(o); saveBundle(c, o); }
        return o;
    }

    public static void saveBundle(Context c, JSONObject o) {
        try {
            FileOutputStream f = new FileOutputStream(new File(c.getFilesDir(), "learned_bundle.json"));
            f.write(o.toString().getBytes(StandardCharsets.UTF_8));
            f.close();
        } catch (Exception ignored) {}
    }

    public static Prediction runPrediction(Context c) throws Exception {
        JSONObject r = loadBundle(c);
        int inD = r.getInt("in_dim"), nC = r.getInt("num_classes");
        JSONArray cj = r.getJSONArray("classes");
        String[] cls = new String[nC];
        Map<String, Integer> idx = new HashMap<>();
        for (int i = 0; i < nC; i++) { cls[i] = cj.getString(i); idx.put(cls[i], i); }

        UsageStatsManager usm = (UsageStatsManager) c.getSystemService(Context.USAGE_STATS_SERVICE);
        long now = System.currentTimeMillis(), lLock = now - 1200000L, pUnl = lLock - 90000L;
        String pApp = "other";
        UsageEvents evs = usm.queryEvents(now - 43200000L, now);
        UsageEvents.Event ev = new UsageEvents.Event();
        while (evs.hasNextEvent()) {
            evs.getNextEvent(ev);
            int t = ev.getEventType();
            long ts = ev.getTimeStamp();
            if (ts > now - 2500L) continue;
            if (t == 15 || t == 18) pUnl = ts;
            else if (t == 16 || t == 17) lLock = ts;
            else if (t == 1 && isUserApp(ev.getPackageName())) pApp = ev.getPackageName();
        }

        float gap = Math.min(720f, Math.max(0f, (now - lLock) / 60000f));
        float pDur = Math.min(180f, Math.max(0.05f, Math.abs(lLock - pUnl) / 60000f));
        Calendar cal = Calendar.getInstance();
        double hr = 2 * Math.PI * (cal.get(Calendar.HOUR_OF_DAY) + cal.get(Calendar.MINUTE) / 60.0) / 24.0;
        double dw = 2 * Math.PI * ((cal.get(Calendar.DAY_OF_WEEK) + 5) % 7) / 7.0;

        float[] x = new float[inD];
        x[0] = (float) Math.sin(hr); x[1] = (float) Math.cos(hr);
        x[2] = (float) Math.sin(dw); x[3] = (float) Math.cos(dw);
        x[4] = (float) Math.log1p(gap); x[5] = (float) Math.log1p(pDur);
        int pi = idx.containsKey(pApp) ? idx.get(pApp) : (nC - 1);
        if (6 + pi < inD) x[6 + pi] = 1f;

        float est = forwardDur(r, x);
        float[] probs = forwardProbs(r, x);
        Integer[] ord = new Integer[nC];
        for (int j = 0; j < nC; j++) ord[j] = j;
        final float[] fp = probs;
        Arrays.sort(ord, new Comparator<Integer>() {
            public int compare(Integer a, Integer b) { return Float.compare(fp[b], fp[a]); }
        });

        List<TargetItem> t3 = new ArrayList<>();
        for (int k = 0; k < nC && t3.size() < 3; k++) {
            if (!cls[ord[k]].startsWith("__free_")) {
                t3.add(new TargetItem(friendlyName(cls[ord[k]]), Math.round(probs[ord[k]] * 100f)));
            }
        }
        return new Prediction(t3.get(0).name, t3.get(0).pct, est, gap, friendlyName(pApp), t3, x);
    }

    public static float forwardDur(JSONObject r, float[] x) throws Exception {
        int inD = r.getInt("in_dim");
        JSONObject w = r.getJSONObject("weights");
        float[] W1 = toF(w.getJSONArray("W1")), b1 = toF(w.getJSONArray("b1"));
        float[] W2 = toF(w.getJSONArray("W2")), b2 = toF(w.getJSONArray("b2"));
        float[] Wd = toF(w.getJSONArray("W_dur")), bd = toF(w.getJSONArray("b_dur"));
        float[] h1 = new float[48], h2 = new float[24];
        for (int j = 0; j < 48; j++) { float s = b1[j]; for (int i = 0; i < inD; i++) s += x[i] * W1[i * 48 + j]; h1[j] = Math.max(0f, s); }
        for (int j = 0; j < 24; j++) { float s = b2[j]; for (int i = 0; i < 48; i++) s += h1[i] * W2[i * 24 + j]; h2[j] = Math.max(0f, s); }
        float ld = bd[0];
        for (int i = 0; i < 24; i++) ld += h2[i] * Wd[i];
        return (float) Math.max(0.2, Math.expm1(Math.min(5.2f, softplus(ld))));
    }

    public static float[] forwardProbs(JSONObject r, float[] x) throws Exception {
        int inD = r.getInt("in_dim"), nC = r.getInt("num_classes");
        JSONArray cj = r.getJSONArray("classes");
        JSONObject w = r.getJSONObject("weights");
        float[] W1 = toF(w.getJSONArray("W1")), b1 = toF(w.getJSONArray("b1"));
        float[] W2 = toF(w.getJSONArray("W2")), b2 = toF(w.getJSONArray("b2"));
        float[] Wa = toF(w.getJSONArray("W_app")), ba = toF(w.getJSONArray("b_app"));
        float[] h1 = new float[48], h2 = new float[24], lg = new float[nC];
        float mx = -1e9f, se = 0f;
        for (int j = 0; j < 48; j++) { float s = b1[j]; for (int i = 0; i < inD; i++) s += x[i] * W1[i * 48 + j]; h1[j] = Math.max(0f, s); }
        for (int j = 0; j < 24; j++) { float s = b2[j]; for (int i = 0; i < 48; i++) s += h1[i] * W2[i * 24 + j]; h2[j] = Math.max(0f, s); }
        for (int j = 0; j < nC; j++) {
            if (cj.getString(j).startsWith("__free_")) { lg[j] = -1e9f; continue; }
            float s = ba[j];
            for (int i = 0; i < 24; i++) s += h2[i] * Wa[i * nC + j];
            lg[j] = s;
            if (s > mx) mx = s;
        }
        for (int j = 0; j < nC; j++) {
            lg[j] = cj.getString(j).startsWith("__free_") ? 0f : (float) Math.exp(lg[j] - mx);
            se += lg[j];
        }
        for (int j = 0; j < nC; j++) lg[j] /= Math.max(1e-9f, se);
        return lg;
    }

    private static float[] fitX(float[] x, int inD) {
        if (x == null || x.length == inD) return x;
        float[] out = new float[inD];
        for (int i = 0; i < Math.min(x.length - 1, inD - 1); i++) out[i] = x[i];
        out[inD - 1] = x[x.length - 1];
        return out;
    }

    public static void trainMulti(Context c, float[] rawX, String fPkg, Map<String, Long> dwell, float tMin, int epochs, boolean incCount) {
        try {
            JSONObject r = loadBundle(c);
            int inD = r.getInt("in_dim"), nC = r.getInt("num_classes");
            float[] x = fitX(rawX, inD);
            if (x == null) return;
            JSONArray cj = r.getJSONArray("classes");
            Map<String, Integer> idx = new HashMap<>();
            for (int i = 0; i < nC; i++) idx.put(cj.getString(i), i);
            JSONObject w = r.getJSONObject("weights");
            float[] W1 = toF(w.getJSONArray("W1")), b1 = toF(w.getJSONArray("b1"));
            float[] W2 = toF(w.getJSONArray("W2")), b2 = toF(w.getJSONArray("b2"));
            float[] Wd = toF(w.getJSONArray("W_dur")), bd = toF(w.getJSONArray("b_dur"));
            float[] Wa = toF(w.getJSONArray("W_app")), ba = toF(w.getJSONArray("b_app"));

            List<String> cand = new ArrayList<>();
            if (fPkg != null) cand.add(fPkg);
            cand.addAll(dwell.keySet());
            for (String pkg : cand) {
                if (pkg != null && !pkg.equals("other") && isUserApp(pkg) && !idx.containsKey(pkg)) {
                    for (int s = 0; s < nC - 1; s++) {
                        if (cj.getString(s).startsWith("__free_")) {
                            cj.put(s, pkg);
                            idx.put(pkg, s);
                            ba[s] = ba[nC - 1];
                            for (int h = 0; h < 24; h++) Wa[h * nC + s] = Wa[h * nC + (nC - 1)];
                            break;
                        }
                    }
                }
            }

            float[] td = new float[nC];
            long tot = 0L;
            for (Long d : dwell.values()) tot += d;
            if (tot > 0L) {
                float wOpen = 0.20f + 0.55f * (float) Math.exp(-Math.max(0.1f, tMin) / 4.0f);
                float wDwell = 1.0f - wOpen;
                td[(fPkg != null && idx.containsKey(fPkg)) ? idx.get(fPkg) : (nC - 1)] += wOpen;
                for (Map.Entry<String, Long> e : dwell.entrySet()) {
                    td[idx.containsKey(e.getKey()) ? idx.get(e.getKey()) : (nC - 1)] += wDwell * ((float) e.getValue() / tot);
                }
            } else {
                td[nC - 1] = 1f;
            }

            float tLog = (float) Math.log1p(Math.min(180.0, Math.max(0.1, tMin)));
            for (int st = 0; st < epochs; st++) {
                float[] z1 = new float[48], h1 = new float[48], z2 = new float[24], h2 = new float[24];
                for (int j = 0; j < 48; j++) { float s = b1[j]; for (int i = 0; i < inD; i++) s += x[i] * W1[i * 48 + j]; z1[j] = s; h1[j] = Math.max(0f, s); }
                for (int j = 0; j < 24; j++) { float s = b2[j]; for (int i = 0; i < 48; i++) s += h1[i] * W2[i * 24 + j]; z2[j] = s; h2[j] = Math.max(0f, s); }
                float rawD = bd[0];
                for (int i = 0; i < 24; i++) rawD += h2[i] * Wd[i];
                float pd = softplus(rawD), dzd = 2f * (pd - tLog) * sigmoid(rawD);

                float[] lg = new float[nC];
                float mx = -1e9f, se = 0f;
                for (int j = 0; j < nC; j++) {
                    if (cj.getString(j).startsWith("__free_")) { lg[j] = -1e9f; continue; }
                    float s = ba[j];
                    for (int i = 0; i < 24; i++) s += h2[i] * Wa[i * nC + j];
                    lg[j] = s;
                    if (s > mx) mx = s;
                }
                for (int j = 0; j < nC; j++) {
                    lg[j] = cj.getString(j).startsWith("__free_") ? 0f : (float) Math.exp(lg[j] - mx);
                    se += lg[j];
                }

                float[] dza = new float[nC], dh2 = new float[24], dh1 = new float[48];
                for (int j = 0; j < nC; j++) {
                    dza[j] = cj.getString(j).startsWith("__free_") ? 0f : ((lg[j] / Math.max(1e-9f, se)) - td[j]);
                }
                for (int i = 0; i < 24; i++) {
                    dh2[i] = dzd * Wd[i];
                    Wd[i] -= 0.008f * h2[i] * dzd;
                    for (int j = 0; j < nC; j++) {
                        dh2[i] += dza[j] * Wa[i * nC + j];
                        Wa[i * nC + j] -= 0.008f * h2[i] * dza[j];
                    }
                }
                bd[0] -= 0.008f * dzd;
                for (int j = 0; j < nC; j++) ba[j] -= 0.008f * dza[j];
                for (int j = 0; j < 24; j++) {
                    float dz2 = z2[j] > 0f ? dh2[j] : 0f;
                    b2[j] -= 0.008f * dz2;
                    for (int i = 0; i < 48; i++) { dh1[i] += dz2 * W2[i * 24 + j]; W2[i * 24 + j] -= 0.008f * h1[i] * dz2; }
                }
                for (int j = 0; j < 48; j++) {
                    float dz1 = z1[j] > 0f ? dh1[j] : 0f;
                    b1[j] -= 0.008f * dz1;
                    for (int i = 0; i < inD; i++) W1[i * 48 + j] -= 0.008f * x[i] * dz1;
                }
            }

            w.put("W1", toJ(W1)); w.put("b1", toJ(b1)); w.put("W2", toJ(W2)); w.put("b2", toJ(b2));
            w.put("W_dur", toJ(Wd)); w.put("b_dur", toJ(bd)); w.put("W_app", toJ(Wa)); w.put("b_app", toJ(ba));
            r.put("classes", cj); r.put("weights", w);
            if (incCount) r.put("online_updates", r.optInt("online_updates", 0) + 1);
            saveBundle(c, r);
        } catch (Exception ignored) {}
    }

    public static int replayMemory(Context c) {
        int tuned = 0;
        JSONArray h = loadHistory(c);
        for (int i = h.length() - 1; i >= 0; i--) {
            try {
                JSONObject it = h.getJSONObject(i);
                if (it.optBoolean("evaluated", false) && it.has("x_vec") && it.has("dwell_map")) {
                    JSONObject dm = it.getJSONObject("dwell_map");
                    Map<String, Long> map = new HashMap<>();
                    Iterator<String> ks = dm.keys();
                    while (ks.hasNext()) { String k = ks.next(); map.put(k, dm.getLong(k)); }
                    trainMulti(c, toF(it.getJSONArray("x_vec")), it.optString("first_pkg", null), map, (float) it.optDouble("actual_min_f", 1.0), 2, false);
                    tuned++;
                }
            } catch (Exception ignored) {}
        }
        return tuned;
    }

    public static JSONArray loadHistory(Context c) {
        try {
            File f = new File(c.getFilesDir(), "history.json");
            if (!f.exists()) return new JSONArray();
            FileInputStream i = new FileInputStream(f);
            byte[] b = new byte[(int) f.length()];
            i.read(b); i.close();
            return new JSONArray(new String(b, StandardCharsets.UTF_8));
        } catch (Exception e) { return new JSONArray(); }
    }

    public static void saveHistory(Context c, JSONArray a) {
        try {
            FileOutputStream f = new FileOutputStream(new File(c.getFilesDir(), "history.json"));
            f.write(a.toString().getBytes(StandardCharsets.UTF_8));
            f.close();
        } catch (Exception ignored) {}
    }

    public static JSONObject loadDaily(Context c) {
        try {
            File f = new File(c.getFilesDir(), "daily_stats.json");
            if (f.exists() && f.length() > 2) {
                FileInputStream i = new FileInputStream(f);
                byte[] b = new byte[(int) f.length()];
                i.read(b); i.close();
                return new JSONObject(new String(b, StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) {}
        return new JSONObject();
    }

    public static void saveDaily(Context c, JSONObject o) {
        try {
            FileOutputStream f = new FileOutputStream(new File(c.getFilesDir(), "daily_stats.json"));
            f.write(o.toString().getBytes(StandardCharsets.UTF_8));
            f.close();
        } catch (Exception ignored) {}
    }

    public static void recordUnlockAndLearn(Context c, Prediction p) {
        try {
            JSONArray old = loadHistory(c);
            long now = System.currentTimeMillis();
            JSONObject daily = loadDaily(c);
            String todayIso = new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(new Date(now));

            if (old.length() > 0) {
                JSONObject last = old.getJSONObject(0);
                if (!last.optBoolean("evaluated", false)) {
                    long pUnl = last.optLong("ts", now - 60000L), lMs = now, cStart = pUnl;
                    String fPkg = null, cPkg = null, prePkg = null;
                    Map<String, Long> dw = new LinkedHashMap<>();
                    List<String> ch = new ArrayList<>();
                    UsageEvents evs = ((UsageStatsManager) c.getSystemService(Context.USAGE_STATS_SERVICE)).queryEvents(pUnl - 30000L, now);
                    UsageEvents.Event ev = new UsageEvents.Event();
                    while (evs.hasNextEvent()) {
                        evs.getNextEvent(ev);
                        int t = ev.getEventType();
                        long ts = ev.getTimeStamp();
                        String pkg = ev.getPackageName();
                        if (ts < pUnl) { if (t == 1 && isUserApp(pkg)) prePkg = pkg; continue; }
                        if ((t == 16 || t == 17) && ts > pUnl + 1000L) { lMs = ts; break; }
                        if (t == 1 && isUserApp(pkg)) {
                            if (cPkg != null && ts > cStart) addDwell(dw, cPkg, ts - cStart);
                            if (fPkg == null) fPkg = pkg;
                            cPkg = pkg; cStart = ts;
                            String fn = friendlyName(pkg);
                            if (ch.isEmpty() || !ch.get(ch.size() - 1).equals(fn)) ch.add(fn);
                        }
                    }
                    if (cPkg != null && lMs > cStart) addDwell(dw, cPkg, lMs - cStart);
                    if (ch.isEmpty() && (lMs - pUnl) > 2500L && prePkg != null) {
                        fPkg = prePkg; dw.put(prePkg, lMs - pUnl); ch.add(friendlyName(prePkg));
                    }

                    float aMin = Math.max(0.1f, (lMs - pUnl) / 60000f);
                    String predApp = last.optString("pred_app");
                    boolean hit = ch.contains(predApp);

                    if (last.has("x_vec")) {
                        JSONObject b0 = loadBundle(c);
                        float[] px = fitX(toF(last.getJSONArray("x_vec")), b0.getInt("in_dim"));
                        float dPre = forwardDur(b0, px);
                        float[] pPre = forwardProbs(b0, px);
                        trainMulti(c, px, fPkg, dw, aMin, 4, true);

                        JSONObject b1 = loadBundle(c);
                        JSONArray cj1 = b1.getJSONArray("classes");
                        float dPost = forwardDur(b1, px);
                        float[] pPost = forwardProbs(b1, px);

                        Map<String, Integer> cIdx = new HashMap<>();
                        for (int i = 0; i < cj1.length(); i++) cIdx.put(cj1.getString(i), i);
                        long[] clsDwell = new long[cj1.length()];
                        boolean[] clsOpened = new boolean[cj1.length()];
                        for (Map.Entry<String, Long> e : dw.entrySet()) {
                            int ix = cIdx.containsKey(e.getKey()) ? cIdx.get(e.getKey()) : (cj1.length() - 1);
                            clsDwell[ix] += e.getValue();
                            clsOpened[ix] = true;
                        }

                        JSONArray allShifts = new JSONArray();
                        for (int i = 0; i < cj1.length(); i++) {
                            String cPkgName = cj1.getString(i);
                            if (cPkgName.startsWith("__free_")) continue;
                            JSONObject row = new JSONObject();
                            float bp = (i < pPre.length ? pPre[i] : 0f) * 100f, ap = pPost[i] * 100f;
                            row.put("name", friendlyName(cPkgName));
                            row.put("opened", clsOpened[i]);
                            row.put("dwell_s", Math.round(clsDwell[i] / 1000f));
                            row.put("before", Math.round(bp * 10f) / 10.0);
                            row.put("after", Math.round(ap * 10f) / 10.0);
                            row.put("delta", Math.round((ap - bp) * 10f) / 10.0);
                            allShifts.put(row);
                        }
                        last.put("all_shifts", allShifts);
                        last.put("dur_shift", String.format(Locale.US, "%.1fm → %.1fm", dPre, dPost));
                        last.put("first_pkg", fPkg != null ? fPkg : "other");
                        last.put("actual_min_f", (double) aMin);
                        JSONObject dm = new JSONObject();
                        for (Map.Entry<String, Long> e : dw.entrySet()) dm.put(e.getKey(), e.getValue());
                        last.put("dwell_map", dm);
                    }

                    String prevIso = last.optString("date_iso", todayIso);
                    JSONObject dRow = daily.optJSONObject(prevIso);
                    if (dRow == null) dRow = new JSONObject();
                    dRow.put("total_min", dRow.optDouble("total_min", 0.0) + aMin);
                    dRow.put("evals", dRow.optInt("evals", 0) + 1);
                    if (hit) dRow.put("hits", dRow.optInt("hits", 0) + 1);
                    dRow.put("updates", dRow.optInt("updates", 0) + 1);
                    JSONObject appMins = dRow.optJSONObject("apps");
                    if (appMins == null) appMins = new JSONObject();
                    for (Map.Entry<String, Long> e : dw.entrySet()) {
                        String fn = friendlyName(e.getKey());
                        appMins.put(fn, appMins.optDouble(fn, 0.0) + (e.getValue() / 60000.0));
                    }
                    dRow.put("apps", appMins);
                    daily.put(prevIso, dRow);

                    last.put("actual_app", ch.isEmpty() ? "Screen Locked" : joinChain(ch));
                    last.put("actual_min", String.format(Locale.US, "%.1f", aMin));
                    last.put("hit", hit);
                    last.put("evaluated", true);
                    old.put(0, last);
                }
            }

            JSONObject tRow = daily.optJSONObject(todayIso);
            if (tRow == null) tRow = new JSONObject();
            tRow.put("unlocks", tRow.optInt("unlocks", 0) + 1);
            daily.put(todayIso, tRow);
            saveDaily(c, daily);

            JSONObject en = new JSONObject();
            en.put("ts", now);
            en.put("hour", Calendar.getInstance().get(Calendar.HOUR_OF_DAY));
            en.put("date_iso", todayIso);
            en.put("time_str", new SimpleDateFormat("MMM dd, hh:mm:ss a", Locale.US).format(new Date(now)));
            en.put("pred_app", p.topAppName);
            en.put("pred_pct", p.topProbPct);
            en.put("est_min", String.format(Locale.US, "%.1f", p.estMinutes));
            en.put("x_vec", toJ(p.inputVec));
            en.put("evaluated", false);

            JSONArray up = new JSONArray();
            up.put(en);
            for (int i = 0; i < Math.min(old.length(), 49); i++) up.put(old.getJSONObject(i));
            saveHistory(c, up);
        } catch (Exception ignored) {}
    }

    public static String exportData(Context c) {
        try {
            File base = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            File outDir = new File(base, "CtMAOS_Backup");
            if (!outDir.exists()) outDir.mkdirs();
            String[] names = {"learned_bundle.json", "history.json", "daily_stats.json"};
            int copied = 0;
            for (String n : names) {
                File s = new File(c.getFilesDir(), n);
                if (!s.exists()) continue;
                FileInputStream in = new FileInputStream(s);
                FileOutputStream out = new FileOutputStream(new File(outDir, n));
                byte[] buf = new byte[4096];
                int len;
                while ((len = in.read(buf)) > 0) out.write(buf, 0, len);
                in.close();
                out.close();
                copied++;
            }
            return "Exported " + copied + " files to Download/CtMAOS_Backup";
        } catch (Exception e) {
            return "Export failed: " + e.getMessage();
        }
    }
}
```
### 4. `src/com/yourname/ctmaos/MainActivity.java`
```java
package com.yourname.ctmaos;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.provider.Settings;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import org.json.JSONArray;
import org.json.JSONObject;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.Collections;
import java.util.Comparator;
import java.util.Date;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public class MainActivity extends Activity {
    private int tab = 0;
    private String filter = "ALL";
    private int page = 0;
    private final Set<Long> expandedTs = new HashSet<>();
    private Calendar calMonth = Calendar.getInstance();
    private String selIso = new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(new Date());

    private Button bNow, bDyno, bHist;
    private LinearLayout tabNow, tabDyno, tabHist, top3Box, histBox, dayBox;
    private GaugeView gauge;
    private TrendView trendV;
    private HourBarView hourV;
    private TextView targetsV, ctxV, calTitle, pageV, overallV;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        ScrollView root = new ScrollView(this);
        root.setBackgroundColor(Color.parseColor("#0D1117"));
        LinearLayout main = new LinearLayout(this);
        main.setOrientation(LinearLayout.VERTICAL);
        main.setPadding(32, 36, 32, 48);

        TextView hdr = txt("CtMAOS", 24f, Color.parseColor("#58A6FF"), true);
        hdr.setPadding(0, 0, 0, 20);
        main.addView(hdr);

        LinearLayout nav = new LinearLayout(this);
        bNow = navBtn("NOW"); bDyno = navBtn("STATS &\nCALENDAR"); bHist = navBtn("HISTORY");
        bNow.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { tab = 0; switchTab(); } });
        bDyno.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { tab = 1; switchTab(); } });
        bHist.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { tab = 2; switchTab(); } });
        nav.addView(bNow); nav.addView(bDyno); nav.addView(bHist);
        main.addView(nav);

        // TAB 0: NOW
        tabNow = new LinearLayout(this);
        tabNow.setOrientation(LinearLayout.VERTICAL);
        LinearLayout gCard = card();
        gauge = new GaugeView(this);
        gauge.setLayoutParams(new LinearLayout.LayoutParams(-1, 420));
        gCard.addView(gauge);
        targetsV = txt("Loading...", 15f, Color.parseColor("#58A6FF"), true);
        targetsV.setGravity(Gravity.CENTER);
        gCard.addView(targetsV);
        tabNow.addView(gCard);

        LinearLayout tCard = card();
        tCard.addView(txt("TOP PREDICTED APPS", 12f, Color.parseColor("#8B949E"), true));
        top3Box = new LinearLayout(this);
        top3Box.setOrientation(LinearLayout.VERTICAL);
        tCard.addView(top3Box);
        tabNow.addView(tCard);

        LinearLayout cCard = card();
        cCard.addView(txt("CURRENT CONTEXT", 12f, Color.parseColor("#8B949E"), true));
        ctxV = txt("", 13f, Color.parseColor("#C9D1D9"), false);
        cCard.addView(ctxV);
        tabNow.addView(cCard);

        LinearLayout actRow = new LinearLayout(this);
        Button refB = m3Btn("REFRESH", Color.parseColor("#0066CC"));
        refB.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { refresh(); } });
        Button permB = m3Btn("USAGE ACCESS", Color.parseColor("#1E252E"));
        permB.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { startActivity(new Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS)); }
        });
        actRow.addView(refB); actRow.addView(permB);
        tabNow.addView(actRow);

        // TAB 1: STATS & CALENDAR
        tabDyno = new LinearLayout(this);
        tabDyno.setOrientation(LinearLayout.VERTICAL);
        LinearLayout calCard = card();
        LinearLayout calHdr = new LinearLayout(this);
        Button prevM = smallBtn("< PREV", Color.parseColor("#E5A93B"));
        prevM.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { calMonth.add(Calendar.MONTH, -1); refresh(); } });
        calTitle = txt("", 13f, Color.parseColor("#E5A93B"), true);
        calTitle.setGravity(Gravity.CENTER);
        calTitle.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        Button nextM = smallBtn("NEXT >", Color.parseColor("#E5A93B"));
        nextM.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { calMonth.add(Calendar.MONTH, 1); refresh(); } });
        calHdr.addView(prevM); calHdr.addView(calTitle); calHdr.addView(nextM);
        calCard.addView(calHdr);

        dayBox = new LinearLayout(this);
        dayBox.setOrientation(LinearLayout.VERTICAL);
        calCard.addView(dayBox);
        tabDyno.addView(calCard);

        LinearLayout trCard = card();
        trCard.addView(txt("ACCURACY OVER TIME (LAST 25 SESSIONS)", 11f, Color.parseColor("#8B949E"), true));
        trendV = new TrendView(this);
        trendV.setLayoutParams(new LinearLayout.LayoutParams(-1, 220));
        trCard.addView(trendV);
        tabDyno.addView(trCard);

        LinearLayout hrCard = card();
        hrCard.addView(txt("UNLOCKS BY HOUR OF DAY", 11f, Color.parseColor("#8B949E"), true));
        hourV = new HourBarView(this);
        hourV.setLayoutParams(new LinearLayout.LayoutParams(-1, 200));
        hrCard.addView(hourV);
        overallV = txt("", 13f, Color.parseColor("#C9D1D9"), false);
        hrCard.addView(overallV);
        tabDyno.addView(hrCard);

        LinearLayout dBtns = new LinearLayout(this);
        Button tuneBtn = m3Btn("RETRAIN HISTORY", Color.parseColor("#0066CC"));
        tuneBtn.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) {
                int n = HabitEngine.replayMemory(MainActivity.this);
                Toast.makeText(MainActivity.this, "Model retrained on " + n + " sessions", Toast.LENGTH_SHORT).show();
                refresh();
            }
        });
        Button expBtn = m3Btn("EXPORT DATA", Color.parseColor("#1E252E"));
        expBtn.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) {
                Toast.makeText(MainActivity.this, HabitEngine.exportData(MainActivity.this), Toast.LENGTH_LONG).show();
            }
        });
        dBtns.addView(tuneBtn); dBtns.addView(expBtn);
        tabDyno.addView(dBtns);

        // TAB 2: HISTORY
        tabHist = new LinearLayout(this);
        tabHist.setOrientation(LinearLayout.VERTICAL);
        LinearLayout fRow = new LinearLayout(this);
        String[] fls = {"ALL", "HITS", "MISSES", "TODAY"};
        for (final String fl : fls) {
            Button fb = m3Btn(fl, Color.parseColor("#161B22"));
            fb.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { filter = fl; page = 0; refresh(); } });
            fRow.addView(fb);
        }
        tabHist.addView(fRow);

        histBox = new LinearLayout(this);
        histBox.setOrientation(LinearLayout.VERTICAL);
        tabHist.addView(histBox);

        LinearLayout pgRow = new LinearLayout(this);
        Button pPrev = m3Btn("< PREV", Color.parseColor("#1E252E"));
        pPrev.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { if (page > 0) { page--; refresh(); } } });
        pageV = txt("Page 1/1", 13f, Color.parseColor("#E5A93B"), true);
        pageV.setGravity(Gravity.CENTER);
        pageV.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        Button pNext = m3Btn("NEXT >", Color.parseColor("#1E252E"));
        pNext.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { page++; refresh(); } });
        Button clrB = m3Btn("CLEAR", Color.parseColor("#4D1A1A"));
        clrB.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { HabitEngine.saveHistory(MainActivity.this, new JSONArray()); refresh(); }
        });
        pgRow.addView(pPrev); pgRow.addView(pageV); pgRow.addView(pNext); pgRow.addView(clrB);
        tabHist.addView(pgRow);

        main.addView(tabNow); main.addView(tabDyno); main.addView(tabHist);
        root.addView(main);
        setContentView(root);
        switchTab();
    }

    @Override
    protected void onResume() {
        super.onResume();
        refresh();
    }

    private void switchTab() {
        tabNow.setVisibility(tab == 0 ? View.VISIBLE : View.GONE);
        tabDyno.setVisibility(tab == 1 ? View.VISIBLE : View.GONE);
        tabHist.setVisibility(tab == 2 ? View.VISIBLE : View.GONE);
        styleNav(bNow, tab == 0); styleNav(bDyno, tab == 1); styleNav(bHist, tab == 2);
        refresh();
    }

    private void refresh() {
        try {
            HabitEngine.Prediction p = HabitEngine.runPrediction(this);
            gauge.setValues(p.topProbPct, p.estMinutes);
            targetsV.setText(p.topAppName);

            top3Box.removeAllViews();
            for (int i = 0; i < p.top3.size(); i++) {
                HabitEngine.TargetItem ti = p.top3.get(i);
                top3Box.addView(txt((i + 1) + ". " + ti.name + " — " + ti.pct + "%", 14f, Color.parseColor("#E6EDF3"), true));
                View bar = new View(this);
                bar.setBackgroundColor(i == 0 ? Color.parseColor("#58A6FF") : Color.parseColor("#30363D"));
                LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(Math.max(12, ti.pct * 6), 14);
                blp.setMargins(0, 4, 0, 12);
                bar.setLayoutParams(blp);
                top3Box.addView(bar);
            }
            ctxV.setText(String.format(Locale.US, "• Last unlock was %.1f min ago\n• Previous app: %s", p.gapMinutes, p.prevAppName));

            JSONArray hist = HabitEngine.loadHistory(this);
            JSONObject daily = HabitEngine.loadDaily(this);
            renderCalendar(daily);
            renderCharts(hist, daily);
            renderHistory(hist);
        } catch (Exception e) {
            targetsV.setText("Err: " + e.getMessage());
        }
    }

    private void renderCalendar(JSONObject daily) {
        dayBox.removeAllViews();
        calTitle.setText(new SimpleDateFormat("MMMM yyyy", Locale.US).format(calMonth.getTime()).toUpperCase(Locale.US));

        LinearLayout wkRow = new LinearLayout(this);
        String[] wds = {"M", "T", "W", "T", "F", "S", "S"};
        for (String w : wds) {
            TextView tv = txt(w, 11f, Color.parseColor("#8B949E"), true);
            tv.setGravity(Gravity.CENTER);
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            wkRow.addView(tv);
        }
        dayBox.addView(wkRow);

        Calendar c = (Calendar) calMonth.clone();
        c.set(Calendar.DAY_OF_MONTH, 1);
        int offset = (c.get(Calendar.DAY_OF_WEEK) + 5) % 7;
        int maxD = c.getActualMaximum(Calendar.DAY_OF_MONTH);
        SimpleDateFormat isoFmt = new SimpleDateFormat("yyyy-MM-dd", Locale.US);

        LinearLayout row = new LinearLayout(this);
        for (int i = 0; i < offset; i++) {
            View sp = new View(this);
            sp.setLayoutParams(new LinearLayout.LayoutParams(0, 72, 1f));
            row.addView(sp);
        }
        for (int d = 1; d <= maxD; d++) {
            c.set(Calendar.DAY_OF_MONTH, d);
            final String dIso = isoFmt.format(c.getTime());
            JSONObject dObj = daily.optJSONObject(dIso);
            int unl = dObj != null ? dObj.optInt("unlocks", 0) : 0;

            LinearLayout cell = new LinearLayout(this);
            cell.setOrientation(LinearLayout.VERTICAL);
            cell.setGravity(Gravity.CENTER);
            GradientDrawable bg = new GradientDrawable();
            bg.setColor(dIso.equals(selIso) ? Color.parseColor("#2A2212") : Color.parseColor("#161B22"));
            if (dIso.equals(selIso)) bg.setStroke(2, Color.parseColor("#E5A93B"));
            cell.setBackground(bg);
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, 76, 1f);
            clp.setMargins(2, 2, 2, 2);
            cell.setLayoutParams(clp);
            cell.addView(txt(String.valueOf(d), 12f, Color.parseColor("#E6EDF3"), true));
            if (unl > 0) cell.addView(txt(unl + "x", 9f, Color.parseColor("#E5A93B"), false));
            cell.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { selIso = dIso; refresh(); } });
            row.addView(cell);
            if ((offset + d) % 7 == 0) { dayBox.addView(row); row = new LinearLayout(this); }
        }
        if (row.getChildCount() > 0) dayBox.addView(row);

        JSONObject sObj = daily.optJSONObject(selIso);
        int u = sObj != null ? sObj.optInt("unlocks", 0) : 0;
        double tm = sObj != null ? sObj.optDouble("total_min", 0.0) : 0.0;
        int ev = sObj != null ? sObj.optInt("evals", 0) : 0;
        int ht = sObj != null ? sObj.optInt("hits", 0) : 0;
        int up = sObj != null ? sObj.optInt("updates", 0) : 0;
        int acc = ev > 0 ? Math.round((ht * 100f) / ev) : 0;

        StringBuilder topStr = new StringBuilder();
        if (sObj != null && sObj.has("apps")) {
            JSONObject apps = sObj.optJSONObject("apps");
            List<String> keys = new ArrayList<>();
            Iterator<String> it = apps.keys();
            while (it.hasNext()) keys.add(it.next());
            final JSONObject fApps = apps;
            Collections.sort(keys, new Comparator<String>() {
                public int compare(String a, String b) { return Double.compare(fApps.optDouble(b, 0), fApps.optDouble(a, 0)); }
            });
            for (int i = 0; i < Math.min(3, keys.size()); i++) {
                if (i > 0) topStr.append(", ");
                topStr.append(String.format(Locale.US, "%s (%.1fm)", keys.get(i), apps.optDouble(keys.get(i), 0)));
            }
        }
        dayBox.addView(txt(String.format(Locale.US,
            "\nDate: %s\n• Unlocks: %d · Screen Time: %.1f min\n• Accuracy: %d%% (%d/%d) · Model Updates: %d\n• Top Apps: %s",
            selIso, u, tm, acc, ht, ev, up, topStr.length() > 0 ? topStr.toString() : "None logged"),
            13f, Color.parseColor("#E6EDF3"), false));
    }

    private void renderCharts(JSONArray hist, JSONObject daily) {
        List<Float> accPts = new ArrayList<>();
        int[] hrBins = new int[24];
        int totalHits = 0, totalEvals = 0;
        for (int i = hist.length() - 1; i >= 0; i--) {
            JSONObject it = hist.optJSONObject(i);
            if (it == null) continue;
            int hr = it.optInt("hour", -1);
            if (hr >= 0 && hr < 24) hrBins[hr]++;
            if (it.optBoolean("evaluated", false)) {
                totalEvals++;
                if (it.optBoolean("hit", false)) totalHits++;
                accPts.add((totalHits * 100f) / totalEvals);
            }
        }
        if (accPts.size() > 25) accPts = accPts.subList(accPts.size() - 25, accPts.size());
        trendV.setPoints(accPts);
        hourV.setBins(hrBins);
        int ovAcc = totalEvals > 0 ? Math.round((totalHits * 100f) / totalEvals) : 0;
        overallV.setText(String.format(Locale.US, "• Overall Accuracy: %d%% (%d/%d)\n• Total Model Updates: %d sessions", ovAcc, totalHits, totalEvals, totalEvals));
    }

    private void renderHistory(JSONArray hist) throws Exception {
        histBox.removeAllViews();
        String todayIso = new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(new Date());
        List<JSONObject> filtered = new ArrayList<>();
        for (int i = 0; i < hist.length(); i++) {
            JSONObject it = hist.getJSONObject(i);
            boolean ev = it.optBoolean("evaluated", false), ok = it.optBoolean("hit", false);
            if (filter.equals("HITS") && (!ev || !ok)) continue;
            if (filter.equals("MISSES") && (!ev || ok)) continue;
            if (filter.equals("TODAY") && !todayIso.equals(it.optString("date_iso"))) continue;
            filtered.add(it);
        }
        int perPage = 8, maxPg = Math.max(1, (int) Math.ceil(filtered.size() / (double) perPage));
        if (page >= maxPg) page = maxPg - 1;
        pageV.setText("Page " + (page + 1) + "/" + maxPg);

        int start = page * perPage, end = Math.min(filtered.size(), start + perPage);
        for (int i = start; i < end; i++) {
            JSONObject it = filtered.get(i);
            boolean ev = it.optBoolean("evaluated", false), ok = it.optBoolean("hit", false);
            LinearLayout c = card();
            GradientDrawable bg = (GradientDrawable) c.getBackground();
            bg.setStroke(2, !ev ? Color.parseColor("#388BFD") : (ok ? Color.parseColor("#2EA043") : Color.parseColor("#DA3633")));

            c.addView(txt(String.format(Locale.US, "%s · Predicted: %s (%d%%, ~%sm)",
                it.optString("time_str"), it.optString("pred_app"), it.optInt("pred_pct"), it.optString("est_min")),
                12f, Color.parseColor("#8B949E"), false));

            if (ev) {
                c.addView(txt((ok ? "HIT  →  " : "MISS  →  ") + it.optString("actual_app") + " (" + it.optString("actual_min") + "m)",
                    14f, ok ? Color.parseColor("#3FB950") : Color.parseColor("#FF7B72"), true));
                if (it.has("dur_shift")) {
                    c.addView(txt("Duration est: " + it.optString("dur_shift"), 12f, Color.parseColor("#E5A93B"), false));
                }
                if (it.has("all_shifts")) {
                    final long tsKey = it.optLong("ts", i);
                    final boolean isExp = expandedTs.contains(tsKey);
                    JSONArray arr = it.getJSONArray("all_shifts");
                    List<JSONObject> rows = new ArrayList<>();
                    for (int k = 0; k < arr.length(); k++) rows.add(arr.getJSONObject(k));
                    Collections.sort(rows, new Comparator<JSONObject>() {
                        public int compare(JSONObject a, JSONObject b) {
                            boolean oa = a.optBoolean("opened", false), ob = b.optBoolean("opened", false);
                            if (oa != ob) return oa ? -1 : 1;
                            if (oa && ob) {
                                int dc = Integer.compare(b.optInt("dwell_s", 0), a.optInt("dwell_s", 0));
                                if (dc != 0) return dc;
                            }
                            return Double.compare(Math.abs(b.optDouble("delta", 0)), Math.abs(a.optDouble("delta", 0)));
                        }
                    });
                    int hiddenCount = 0;
                    boolean addedOpenedHdr = false, addedClosedHdr = false;
                    for (JSONObject r : rows) {
                        boolean op = r.optBoolean("opened", false);
                        double dl = r.optDouble("delta", 0.0);
                        if (!isExp && !op && Math.abs(dl) < 1.0) { hiddenCount++; continue; }
                        if (isExp && op && !addedOpenedHdr) {
                            addedOpenedHdr = true;
                            TextView h1 = txt("OPENED IN SESSION:", 11f, Color.parseColor("#58A6FF"), true);
                            h1.setPadding(0, 8, 0, 2);
                            c.addView(h1);
                        }
                        if (isExp && !op && !addedClosedHdr) {
                            addedClosedHdr = true;
                            TextView h2 = txt("NOT OPENED (DECAYED):", 11f, Color.parseColor("#8B949E"), true);
                            h2.setPadding(0, 8, 0, 2);
                            c.addView(h2);
                        }
                        int ds = r.optInt("dwell_s", 0);
                        String tag = op ? (ds >= 60 ? (ds / 60) + "m " + (ds % 60) + "s" : (ds > 0 ? ds + "s" : "<1s")) : "not opened";
                        String line = String.format(Locale.US, "%s %s (%s): %.1f%% → %.1f%% (%s%.1f%%)",
                            dl >= 0 ? "▲" : "▼", r.optString("name"), tag, r.optDouble("before", 0), r.optDouble("after", 0), dl >= 0 ? "+" : "", dl);
                        c.addView(txt(line, 12f, op ? Color.parseColor("#79C0FF") : Color.parseColor("#D8DEE9"), op));
                    }
                    if (hiddenCount > 0 || isExp) {
                        Button tog = new Button(this);
                        tog.setText(isExp ? "SHOW LESS" : ("SHOW ALL " + rows.size() + " APPS (+" + hiddenCount + " MORE)"));
                        tog.setTextSize(11f);
                        tog.setTextColor(Color.parseColor("#E5A93B"));
                        tog.setTypeface(Typeface.DEFAULT_BOLD);
                        GradientDrawable bg2 = new GradientDrawable();
                        bg2.setColor(Color.parseColor("#1E252E"));
                        bg2.setStroke(1, Color.parseColor("#3B4654"));
                        bg2.setCornerRadius(6f);
                        tog.setBackground(bg2);
                        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(-1, -2);
                        blp.setMargins(0, 10, 0, 0);
                        tog.setLayoutParams(blp);
                        tog.setOnClickListener(new View.OnClickListener() {
                            public void onClick(View v) {
                                if (expandedTs.contains(tsKey)) expandedTs.remove(tsKey);
                                else expandedTs.add(tsKey);
                                refresh();
                            }
                        });
                        c.addView(tog);
                    }
                }
            } else {
                c.addView(txt("Currently observing this session...", 13f, Color.parseColor("#58A6FF"), true));
            }
            histBox.addView(c);
        }
    }

    private LinearLayout card() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setPadding(24, 20, 24, 20);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(Color.parseColor("#161B22"));
        bg.setStroke(1, Color.parseColor("#30363D"));
        bg.setCornerRadius(12f);
        l.setBackground(bg);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.setMargins(0, 0, 0, 18);
        l.setLayoutParams(lp);
        return l;
    }

    private TextView txt(String s, float sz, int col, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s); t.setTextSize(sz); t.setTextColor(col);
        if (bold) t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }

    private Button navBtn(String s) {
        Button b = new Button(this);
        b.setText(s); b.setTextSize(12f); b.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, 110, 1f);
        lp.setMargins(4, 0, 4, 16);
        b.setLayoutParams(lp);
        return b;
    }

    private void styleNav(Button b, boolean act) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(act ? Color.parseColor("#0066CC") : Color.parseColor("#161B22"));
        bg.setStroke(1, Color.parseColor("#30363D"));
        bg.setCornerRadius(8f);
        b.setBackground(bg);
        b.setTextColor(act ? Color.WHITE : Color.parseColor("#C9D1D9"));
    }

    private Button m3Btn(String s, int col) {
        Button b = new Button(this);
        b.setText(s); b.setTextSize(12f); b.setTextColor(Color.WHITE); b.setTypeface(Typeface.DEFAULT_BOLD);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(col); bg.setCornerRadius(8f);
        b.setBackground(bg);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, 108, 1f);
        lp.setMargins(6, 6, 6, 6);
        b.setLayoutParams(lp);
        return b;
    }

    private Button smallBtn(String s, int col) {
        Button b = new Button(this);
        b.setText(s); b.setTextSize(11f); b.setTextColor(col); b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackgroundColor(Color.TRANSPARENT);
        return b;
    }

    static class GaugeView extends View {
        private int pct = 0; private float mins = 0f;
        private final Paint pBg = new Paint(Paint.ANTI_ALIAS_FLAG), pFg = new Paint(Paint.ANTI_ALIAS_FLAG), pTxt = new Paint(Paint.ANTI_ALIAS_FLAG);
        public GaugeView(Context c) {
            super(c);
            pBg.setStyle(Paint.Style.STROKE); pBg.setStrokeWidth(26f); pBg.setColor(Color.parseColor("#21262D"));
            pFg.setStyle(Paint.Style.STROKE); pFg.setStrokeWidth(26f); pFg.setColor(Color.parseColor("#1F6FEB"));
            pTxt.setTextAlign(Paint.Align.CENTER); pTxt.setTypeface(Typeface.DEFAULT_BOLD);
        }
        public void setValues(int p, float m) { pct = p; mins = m; invalidate(); }
        @Override
        protected void onDraw(Canvas c) {
            float cx = getWidth() / 2f, cy = getHeight() / 2f + 20f, r = Math.min(cx, cy) - 36f;
            RectF oval = new RectF(cx - r, cy - r, cx + r, cy + r);
            c.drawArc(oval, 135f, 270f, false, pBg);
            c.drawArc(oval, 135f, 270f * (pct / 100f), false, pFg);
            pTxt.setColor(Color.WHITE); pTxt.setTextSize(54f);
            c.drawText(pct + "%", cx, cy, pTxt);
            pTxt.setColor(Color.parseColor("#E5A93B")); pTxt.setTextSize(24f);
            c.drawText(String.format(Locale.US, "EST. %.1f MIN", mins), cx, cy + 36f, pTxt);
        }
    }

    static class TrendView extends View {
        private List<Float> pts = new ArrayList<>();
        private final Paint pLine = new Paint(Paint.ANTI_ALIAS_FLAG);
        public TrendView(Context c) {
            super(c);
            pLine.setColor(Color.parseColor("#1F6FEB")); pLine.setStrokeWidth(6f); pLine.setStyle(Paint.Style.STROKE);
        }
        public void setPoints(List<Float> l) { pts = l; invalidate(); }
        @Override
        protected void onDraw(Canvas c) {
            if (pts.size() < 2) return;
            Path path = new Path();
            float w = getWidth() - 32f, h = getHeight() - 32f;
            for (int i = 0; i < pts.size(); i++) {
                float x = 16f + (w * i) / (pts.size() - 1);
                float y = 16f + h * (1f - (pts.get(i) / 100f));
                if (i == 0) path.moveTo(x, y); else path.lineTo(x, y);
            }
            c.drawPath(path, pLine);
        }
    }

    static class HourBarView extends View {
        private int[] bins = new int[24];
        private final Paint pBar = new Paint(Paint.ANTI_ALIAS_FLAG);
        public HourBarView(Context c) { super(c); pBar.setColor(Color.parseColor("#E5A93B")); }
        public void setBins(int[] b) { bins = b; invalidate(); }
        @Override
        protected void onDraw(Canvas c) {
            int mx = 1;
            for (int v : bins) if (v > mx) mx = v;
            float bw = (getWidth() - 32f) / 24f, h = getHeight() - 24f;
            for (int i = 0; i < 24; i++) {
                float bh = (bins[i] / (float) mx) * h;
                c.drawRect(16f + i * bw + 2f, getHeight() - 12f - bh, 16f + (i + 1) * bw - 2f, getHeight() - 12f, pBar);
            }
        }
    }
}
```

---

## Step 3: Build & Sign the APK Directly in Termux

```bash
# 1. Install build tools
pkg update && pkg upgrade -y
pkg install -y openjdk-17 aapt dx apksigner python

# 2. Generate a local signing key (once)
mkdir -p ~/CtMAOSApp/build
keytool -genkey -v -keystore ~/CtMAOSApp/build/debug.keystore \
  -storepass android -alias androiddebugkey -keypass android \
  -keyalg RSA -keysize 2048 -validity 10000 \
  -dname "CN=CtMAOS,O=Local,C=US"

# 3. Compile, package, sign, and copy APK
PROJ=~/CtMAOSApp
rm -rf "$PROJ/build/classes" && mkdir -p "$PROJ/build/classes" "$PROJ/res"
AJ=$(find "$PREFIX" -name "android.jar" 2>/dev/null | head -n 1)

aapt package -f -m -J "$PROJ/src" -M "$PROJ/AndroidManifest.xml" -S "$PROJ/res" -I "$AJ"
javac --release 8 -cp "$AJ" -d "$PROJ/build/classes" $(find "$PROJ/src" -name "*.java")
dx --dex --output="$PROJ/build/classes.dex" "$PROJ/build/classes"
aapt package -f -M "$PROJ/AndroidManifest.xml" -S "$PROJ/res" -A "$PROJ/assets" -I "$AJ" -F "$PROJ/build/unsigned.apk"
cd "$PROJ/build" && aapt add unsigned.apk classes.dex
apksigner sign --ks "$PROJ/build/debug.keystore" --ks-pass pass:android --key-pass pass:android \
  --out "$PROJ/build/CtMAOS.apk" "$PROJ/build/unsigned.apk"

# [REPLACE] Update destination path if copying to an external SD card
cp "$PROJ/build/CtMAOS.apk" /sdcard/Download/CtMAOS.apk && echo "DONE! CtMAOS.apk ready in Download/"
```

### First-Run Activation
1. Install **`CtMAOS.apk`** from your Download folder.
2. Open **CtMAOS**, tap **`USAGE ACCESS`**, and toggle **CtMAOS** **ON** in Android Settings.
3. Lock and unlock your phone normally—CtMAOS will silently capture context, predict your next app and session length, and adapt its weights after every session.
