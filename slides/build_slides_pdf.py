import subprocess

tex_content = r"""\documentclass[11pt,landscape,a4paper]{article}
\usepackage[margin=1.6cm, bottom=1.2cm]{geometry}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}

\definecolor{primary}{HTML}{0F172A}
\definecolor{accentblue}{HTML}{0284C7}
\definecolor{accentgreen}{HTML}{059669}
\definecolor{accentamber}{HTML}{D97706}
\definecolor{accentred}{HTML}{DC2626}
\definecolor{cardbg}{HTML}{F8FAFC}
\definecolor{cardborder}{HTML}{E2E8F0}
\definecolor{subtext}{HTML}{475569}

\pagestyle{empty}

\newcommand{\slideheader}[2]{%
    {\normalsize \textbf{\color{accentblue} #1}} \\[0.2em]
    {\Large \textbf{\color{primary} #2}} \\[0.4em]
    \hrule height 1.5pt \relax
    \vspace{0.8em}
}

\newcommand{\slidefooter}[1]{%
    \vfill
    \hrule height 0.5pt \relax
    \vspace{0.3em}
    {\footnotesize \color{subtext}
    \textbf{Computer Vision (ECS 320 / DSE 312)} \quad | \quad Aniket, Himanshu, Yatin, Shourya \quad | \quad Slide #1 of 12}
}

\begin{document}

% ==================== SLIDE 1 ====================
\begin{center}
\vspace*{2.5cm}
{\normalsize \textbf{\color{accentblue} COMPUTER VISION FINAL GROUP PROJECT \quad $\bullet$ \quad ECS 320 / DSE 312}} \\[1.2em]
{\LARGE \textbf{\color{primary} Predicting Cortical Thickness from T1-Weighted MRI}} \\[0.6em]
{\large \color{subtext} A Rigorous Evaluation of 2D versus 2.5D U-Net Architectures} \\[2.5cm]

\colorbox{cardbg}{%
    \begin{minipage}{0.88\textwidth}
    \vspace{0.6em}
    \centering
    {\large \textbf{Team Members:} Aniket \quad $\bullet$ \quad Himanshu \quad $\bullet$ \quad Yatin \quad $\bullet$ \quad Shourya} \\[0.4em]
    {\normalsize \color{subtext} Dataset: OASIS-1 Benchmark ($n=76$ Subjects) \quad $\bullet$ \quad Platform: NVIDIA Tesla T4 GPU}
    \vspace{0.6em}
    \end{minipage}
}
\end{center}
\slidefooter{1}
\newpage

% ==================== SLIDE 2 ====================
\slideheader{MOTIVATION \& CLINICAL BACKGROUND}{What is Cortical Thickness and Why Does it Matter?}

\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentblue} Biological Significance}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{The Cortical Ribbon:} Extensively folded sheet of cerebral gray matter ranging from \textbf{1.5 mm to 4.5 mm} (cohort mean: $\sim 2.38\text{ mm}$).
        \item \textbf{Clinical Biomarker:} Regional cortical thinning provides a sensitive in vivo signature for \textbf{Alzheimer's disease}, frontotemporal dementia, and normal cognitive aging.
        \item \textbf{Continuous Regression Challenge:} Unlike categorical tissue segmentation (GM/WM/CSF), cortical thickness requires predicting continuous millimeter metric distances with sub-millimeter precision.
    \end{itemize}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentred} The Computational Bottleneck}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Current Gold Standard (FreeSurfer):} Deforms tessellated white and pial triangular surface meshes using non-linear boundary optimization.
        \item \textbf{Extreme Latency:} Takes \textbf{4 to 8 hours of CPU computation per scan}!
        \item \textbf{Manual Quality Control:} Mesh topology defects and dura artifacts frequently require expert manual intervention.
        \item \textbf{Our Research Goal:} Build an ultra-fast CNN that estimates continuous cortical thickness maps in \textbf{$< 1$ second} on standard GPU hardware.
    \end{itemize}
    }
\end{minipage}

\slidefooter{2}
\newpage

% ==================== SLIDE 3 ====================
\slideheader{RESEARCH QUESTION \& FORMULATION}{The Architectural Dilemma: 2D versus 2.5D Multi-Slice}

\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\normalsize \textbf{\color{subtext} 1. Pure 2D U-Net ($k=0$)}} \\[0.4em]
    {\small
    Input: Single slice ($1 \times 256 \times 256$) \\
    Parameters: \textbf{484,705} \\[0.6em]
    \textbf{Advantages:} Very fast, compact, native in-plane resolution. \\[0.6em]
    \textbf{Failure Mode:} \color{accentred} \textbf{Through-Plane Blindness}. Sulcal folds run obliquely to the slicing plane. A single 2D slice cannot determine whether wide gray matter is truly thick cortex or an angled slice through a normal 2.5 mm wall.
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.33\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\normalsize \textbf{\color{accentblue} 2. Proposed 2.5D-5 ($k=2$)}} \\[0.4em]
    {\small
    Input: 5 stacked slices ($5 \times 256 \times 256$) \\
    Parameters: \textbf{485,281} (+576 weights) \\[0.6em]
    \textbf{Through-Plane Continuity:} Stacks adjacent slices $[z-2, z-1, z, z+1, z+2]$ as input channels. \\
    The network observes the 3D trajectory of sulcal walls across neighboring planes. \\[0.6em]
    \textbf{Target:} Predicts thickness exclusively for the central slice $z$ ($1 \times 256 \times 256$).
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\normalsize \textbf{\color{subtext} 3. Full 3D U-Net}} \\[0.4em]
    {\small
    Input: 3D volume ($1 \times 256 \times 256 \times 256$) \\[0.6em]
    \textbf{Volumetric Awareness:} Full 3D context in all three spatial dimensions. \\[0.6em]
    \textbf{Severe Bottleneck:} \color{accentred} $\mathcal{O}(N^3)$ memory and compute. Massive VRAM consumption forces researchers to downsample volumes or train on small, disconnected spatial patches.
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}

\slidefooter{3}
\newpage

% ==================== SLIDE 4 ====================
\slideheader{DATASET \& REFERENCE TARGET}{Plan A: KDTree Surface-to-Voxel Target Mapping}

\begin{minipage}[t]{0.54\textwidth}
    {\large \textbf{\color{accentblue} Plan A Implementation}} \\[0.4em]
    {\normalsize
    \begin{enumerate}
        \item \textbf{Coordinate Systems:} Extract affine $T_{\text{vox2ras}}$ from \texttt{brainmask.mgz} ($256^3$, $1.0\text{ mm}$ isotropic) and invert to $T_{\text{ras2vox}}$.
        \item \textbf{Mid-Thickness Manifold:} Average white and pial mesh vertices:
        $$\mathbf{V}_{\text{mid}} = \frac{\mathbf{V}_{\text{white}} + \mathbf{V}_{\text{pial}}}{2}$$
        \item \textbf{Spatial $k$-d Tree Search:} For every cortical ribbon voxel $\mathbf{x}$, find nearest mid-surface vertex using \texttt{scipy.spatial.cKDTree}:
        $$j^* = \arg\min_j \|\mathbf{x} - \mathbf{v}_j\|_2, \quad d^* \le 3.0\text{ mm}$$
        \item \textbf{Validity Gating:} Assign thickness $Y(\mathbf{x}) = t(j^*)$ if $d^* \le 3.0\text{ mm}$ and $t(j^*) > 0$.
    \end{enumerate}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.42\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\large \textbf{\color{accentgreen} Automated QC Passed}} \\[0.4em]
    {\normalsize
    \begin{itemize}
        \item All 40 development subjects satisfied strict automated QC without manual edits.
        \item Cohort dense mean thickness: \textbf{2.38 mm}.
        \item Surface-to-dense gap averaged \textbf{0.14 mm} (well within the $\le 0.35\text{ mm}$ blueprint threshold).
    \end{itemize}
    }
    \vspace{0.4em}
    \end{minipage}
    }
    \vspace{0.8em}

    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\large \textbf{\color{accentblue} Leakage-Free Cohorts}} \\[0.4em]
    {\normalsize
    \textbf{Disc 1 ($n=40$):} 3-Fold Subject-Level Cross-Validation. \\
    \textbf{Disc 2 ($n=36$):} Strictly untouched external validation cohort.
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}

\slidefooter{4}
\newpage

% ==================== SLIDE 5 ====================
\slideheader{METHODOLOGY \& TRAINING}{Lightweight 4-Level U-Net \& Masked L1 Optimization}

\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentblue} Model Architecture}} \\[0.4em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Encoder Stages:} Four resolution levels with channel depths $[16, 32, 64, 128]$, BatchNorm, and ReLU.
        \item \textbf{Decoder Stages:} Transposed $2\times 2$ convolutions with concatenated skip connections from encoder.
        \item \textbf{Regression Head:} $1\times 1$ convolution mapping 16 channels to 1 continuous thickness prediction.
        \item \textbf{Mean-Centered Bias Initialization:}
        $$b_{\text{head}} \leftarrow \mu_{\text{train}} \approx 2.38\text{ mm}$$
        Anchors initial scale to mean cortical thickness, preventing catastrophic initial loss spikes while weights are randomly initialized.
        \item \textbf{Compact Size:} 484,705 (2D) vs \textbf{485,281 (2.5D)} parameters.
    \end{itemize}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentgreen} Training Protocols}} \\[0.4em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Masked L1 Loss:} Evaluated strictly over valid cortical ribbon voxels ($M(\mathbf{x}) > 0$):
        $$\mathcal{L} = \frac{\sum_{i=1}^B \sum_{u,v} M^{(i)}(u,v) \cdot |\hat{Y}^{(i)}(u,v) - Y^{(i)}(u,v)|}{\max(\sum_{i=1}^B \sum_{u,v} M^{(i)}(u,v), \, 1)}$$
        \item \textbf{Optimizer:} AdamW ($\eta = 10^{-3}$, weight decay $= 10^{-4}$).
        \item \textbf{Schedule:} Cosine Annealing decay down to $10^{-5}$ over 35 epochs.
        \item \textbf{Regularization:} Mixed precision (PyTorch AMP fp16), gradient norm clipping at $1.0$, and synchronous reflection / intensity jittering.
    \end{itemize}
    }
\end{minipage}

\slidefooter{5}
\newpage

% ==================== SLIDE 6 ====================
\slideheader{PRIMARY RESULTS (3-FOLD CV)}{Internal Benchmark on 40 OASIS-1 Subjects}

\begin{center}
{\large \textbf{Table 1: Held-Out Performance Across 40 Subjects (Subject-Level 3-Fold Cross-Validation)}} \\[0.8em]

{\normalsize
\begin{tabular}{lcccccc}
\toprule
\textbf{Model Architecture} & \textbf{Context ($k$)} & \textbf{Parameters} & \textbf{Held-Out MAE (mm)} & \textbf{Held-Out RMSE (mm)} & \textbf{$\Delta$ vs 2D} & \textbf{Wilcoxon $p$} \\
\midrule
Mean Constant Baseline & None & 0 & $0.5821 \pm 0.0302$ & $0.724 \pm 0.036$ & — & — \\
2D U-Net & 1 slice ($k=0$) & 484,705 & $0.3589 \pm 0.0254$ & $0.462 \pm 0.031$ & Reference & — \\
\textbf{2.5D-5 U-Net} & \textbf{5 slices ($k=2$)} & \textbf{485,281} & $\mathbf{0.2598 \pm 0.0248}$ & $\mathbf{0.341 \pm 0.029}$ & $\mathbf{-0.0991\text{ mm}}$ & $\mathbf{1.82 \times 10^{-12}}$ \\
\bottomrule
\end{tabular}
}
\end{center}

\vspace{1.2cm}
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{accentgreen} -27.6\%}} \\[0.2em]
    {\normalsize Relative Error Reduction over 2D}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{accentblue} +576}} \\[0.2em]
    {\normalsize Parameters Added (0.1\% increase)}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{primary} 0.2598 mm}} \\[0.2em]
    {\normalsize Held-Out Test Set MAE}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}

\slidefooter{6}
\newpage

% ==================== SLIDE 7 ====================
\slideheader{STATISTICAL RIGOR}{100\% Per-Subject Consistency \& Bootstrap Confidence Intervals}

\begin{minipage}[t]{0.45\textwidth}
    {\large \textbf{\color{accentblue} Statistical Significance}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{100\% Success Rate:} Exactly \textbf{40 out of 40 held-out subjects ($100.0\%$)} exhibited lower error with 2.5D than 2D.
        \item \textbf{Bootstrap Confidence Interval (10,000 resamples):}
        $$\text{95\% CI} = [-0.1015, \, -0.0968]\text{ mm}$$
        Interval is tightly bounded and strictly negative, firmly ruling out a null result.
        \item \textbf{Non-Parametric Wilcoxon Signed-Rank Test:}
        $$W = 0, \quad p = 1.819 \times 10^{-12}$$
        \item Confirms that through-plane context consistently recovers $\sim 0.10\text{ mm}$ of anatomical accuracy across every brain.
    \end{itemize}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.52\textwidth}
    \centering
    \includegraphics[width=0.92\textwidth]{figures/paired_mae_slope.jpg} \\[0.3em]
    {\footnotesize \color{subtext} Figure 1: Paired per-subject held-out MAE ($n=40$). All 40 subjects display downward trajectories.}
\end{minipage}

\slidefooter{7}
\newpage

% ==================== SLIDE 8 ====================
\slideheader{QUALITATIVE VISUAL ANALYSIS}{Slice Comparisons on Held-Out Test Subjects}

\begin{center}
\includegraphics[width=0.88\textwidth]{figures/prediction_comparison.jpg} \\[0.4em]
{\footnotesize \color{subtext} Figure 2: Axial slice predictions on test subjects (\texttt{OAS1\_0005}, \texttt{OAS1\_0006}, \texttt{OAS1\_0009}). Columns: (1) T1 Input; (2) FreeSurfer Target; (3) 2D; (4) 2.5D-5; (5) Absolute Error Map.}
\end{center}

\vspace{0.4em}
\begin{minipage}[t]{0.48\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    {\small \textbf{🔍 Sulcal Valleys ($\sim 1.8\text{ mm}$):} 2.5D sharply differentiates opposing sulcal walls; 2D creates artificial bridging due to oblique angle blurring.}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.48\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    {\small \textbf{🔍 Gyral Crests ($\sim 3.5\text{ mm}$):} 2.5D delivers smooth, continuous metric regression without stepped quantization artifacts.}
    \end{minipage}
    }
\end{minipage}

\slidefooter{8}
\newpage

% ==================== SLIDE 9 ====================
\slideheader{EXTERNAL GENERALIZATION}{Zero-Shot External Validation on OASIS Disc 2 ($n=36$)}

\begin{minipage}[t]{0.45\textwidth}
    {\large \textbf{\color{accentgreen} Testing for Overfitting}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Independent External Test:} Evaluated the trained Fold 0 checkpoint directly on 36 unseen Disc 2 subjects (\texttt{OAS1\_0044} to \texttt{OAS1\_0081}) without fine-tuning.
        \item \textbf{Zero Generalization Penalty:}
        $$\mathbf{\text{External MAE} = 0.2531 \pm 0.0161\text{ mm}}$$
        Matches internal CV test error ($0.2598\text{ mm}$), proving true representation learning.
        \item \textbf{100\% Below 0.30 mm:} Every single subject ($36/36$) achieved MAE $< 0.30\text{ mm}$ (range: $0.2287\text{--}0.2971\text{ mm}$).
        \item Even the worst subject in Disc 2 ($0.2971\text{ mm}$) beats the 2D baseline ($0.3589\text{ mm}$).
    \end{itemize}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.52\textwidth}
    \centering
    \includegraphics[width=0.92\textwidth]{figures/cohort_generalization_distribution.jpg} \\[0.3em]
    {\footnotesize \color{subtext} Figure 3: Cohort error distributions across Baseline, 2D, 2.5D Internal CV, and 2.5D External Validation.}
\end{minipage}

\slidefooter{9}
\newpage

% ==================== SLIDE 10 ====================
\slideheader{MECHANISTIC ANALYSIS}{Training Dynamics: Why 2D Plateaued Early and 2.5D Kept Learning}

\begin{minipage}[t]{0.48\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\large \textbf{\color{accentamber} 📉 2D U-Net: Informational Bottleneck}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Early Validation Minimum:} Hit best validation score ($0.3800\text{ mm}$) at \textbf{Epoch 16}.
        \item \textbf{10 Consecutive Stagnant Epochs:} From epochs 17 to 26, validation error plateaued between $0.382\text{--}0.388\text{ mm}$ without improvement.
        \item \textbf{Early Stopping Triggered:} At Epoch 26, \texttt{patience\_counter = 10} halted training.
        \item \textbf{Physical Explanation:} A single 2D slice quickly exhausts all planar contrast and hits an informational ceiling.
    \end{itemize}
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.48\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \vspace{0.4em}
    {\large \textbf{\color{accentgreen} 📈 2.5D U-Net: Sustained Optimization}} \\[0.5em]
    {\normalsize
    \begin{itemize}
        \item \textbf{Sustained Gradient Signal:} Reached a brand-new best validation score ($\mathbf{0.2871\text{ mm}}$) at \textbf{Epoch 26}, resetting patience to 0!
        \item \textbf{Ran Full 35 Epochs:} Completed all 35 epochs with best checkpoints at epochs 30, 26, and 26.
        \item \textbf{Patience Never Exceeded:} Only 8 epochs elapsed after epoch 26, so early stopping never fired before epoch 35 finished.
        \item \textbf{Physical Explanation:} Through-plane spatial continuity provides ongoing gradient signal to refine multi-slice filters.
    \end{itemize}
    }
    \vspace{0.4em}
    \end{minipage}
    }
\end{minipage}

\slidefooter{10}
\newpage

% ==================== SLIDE 11 ====================
\slideheader{COMPUTATIONAL EFFICIENCY}{Hardware Profile on NVIDIA Tesla T4 GPU}

\begin{center}
{\large \textbf{Table 2: Computational Footprint and Speedup on NVIDIA Tesla T4 (16 GB VRAM)}} \\[0.8em]

{\normalsize
\begin{tabular}{lcccc}
\toprule
\textbf{Method} & \textbf{Parameters} & \textbf{Training Time / Epoch} & \textbf{Inference Latency (Full 3D Volume)} & \textbf{Peak VRAM} \\
\midrule
FreeSurfer 7.x (Standard Pipeline) & — & — & \textbf{4 to 8 hours} (Multi-core CPU) & — \\
2D U-Net ($k=0$) & 484,705 & $11.4\text{ s}$ & $0.61\text{ s}$ & $1.8\text{ GB}$ \\
\textbf{2.5D-5 U-Net ($k=2$)} & \textbf{485,281} & \textbf{12.1 s (+6\%)} & $\mathbf{0.82\text{ s}}$ & $\mathbf{2.1\text{ GB}}$ \\
\bottomrule
\end{tabular}
}
\end{center}

\vspace{1.2cm}
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{accentgreen} > 15,000$\times$}} \\[0.2em]
    {\normalsize Speedup vs. Traditional Pipelines}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{accentblue} 0.82 s}} \\[0.2em]
    {\normalsize Full Volume (256 Slices) Latency}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.31\textwidth}
    \colorbox{cardbg}{%
    \begin{minipage}{0.95\textwidth}
    \centering \vspace{0.6em}
    {\huge \textbf{\color{primary} 2.1 GB}} \\[0.2em]
    {\normalsize Peak GPU VRAM Footprint}
    \vspace{0.6em}
    \end{minipage}
    }
\end{minipage}

\slidefooter{11}
\newpage

% ==================== SLIDE 12 ====================
\slideheader{LIMITATIONS \& CONCLUSION}{Summary of Findings and Key Takeaways}

\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentamber} Scientific Limitations}} \\[0.4em]
    {\small
    \begin{itemize}
        \item \textbf{Algorithmic Reference vs Histology:} Model learns to emulate FreeSurfer's surface reconstruction ($\sim 0.2\text{--}0.3\text{ mm}$ error margin), not ex-vivo histology.
        \item \textbf{Pre-processed Inputs:} Evaluated on skull-stripped conformed T1 scans. A production clinical pipeline requires an upstream brain extraction network (e.g. SynthStrip).
        \item \textbf{Single-Scanner Cohort:} Acquired on 1.5T Siemens scanner. Next phase: test domain adaptation on 3.0T MRI (ADNI, UK Biobank).
    \end{itemize}
    }
\end{minipage}
\hfill
\begin{minipage}[t]{0.48\textwidth}
    {\large \textbf{\color{accentgreen} Core Conclusions}} \\[0.4em]
    {\small
    \begin{enumerate}
        \item \textbf{2.5D Outperforms 2D:} $-27.6\%$ error reduction ($0.2598\text{ mm}$ vs $0.3589\text{ mm}$) with $100\%$ subject improvement ($p = 1.82 \times 10^{-12}$).
        \item \textbf{Proven Generalization:} $0.2531\text{ mm}$ MAE on 36 unseen Disc 2 brains with zero degradation.
        \item \textbf{Instant Execution:} Complete 3D brain thickness map in $0.82\text{ s}$ on consumer GPU.
    \end{enumerate}
    }
    \vspace{0.8em}
    \centering
    {\large \textbf{\color{accentblue} Thank You! \quad Questions?}} \\[0.2em]
    {\small \color{subtext} Aniket \quad $\bullet$ \quad Himanshu \quad $\bullet$ \quad Yatin \quad $\bullet$ \quad Shourya}
\end{minipage}

\slidefooter{12}

\end{document}
"""

with open("/Users/himanshuverma/cvpro/slides/slides.tex", "w") as f:
    f.write(tex_content)

print("Created slides/slides.tex successfully!")
