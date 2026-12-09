import os
import matplotlib
os.environ['MPLCONFIGDIR'] = '/tmp/mpl_config'
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle

def create_unet_diagram():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Color Palette - Professional Medical Imaging Style
    c_enc = '#2B6CB0'       # Deep Blue (Encoder)
    c_btn = '#9B2C2C'       # Deep Red/Crimson (Bottleneck)
    c_dec = '#2C7A7B'       # Teal / Turquoise (Decoder)
    c_skip = '#DD6B20'      # Amber / Orange (Skip connection)
    c_head = '#38A169'      # Green (Regression Head)
    c_io = '#4A5568'        # Slate Grey (Inputs / Targets)
    c_box_bg = '#F7FAFC'

    # Title & Subtitle
    ax.text(8.0, 9.6, '2.5D Multi-Slice U-Net Architecture (k=2)', 
            fontsize=20, fontweight='bold', ha='center', va='center', color='#1A202C', fontfamily='sans-serif')
    ax.text(8.0, 9.2, '4-Level Symmetrical Architecture | 483,025 Parameters | Input: 5 Adjacent Slices [z-2, z-1, z, z+1, z+2] | Output: Slice z Thickness Map', 
            fontsize=11, ha='center', va='center', color='#718096', fontfamily='sans-serif')

    # Helper function for blocks
    def draw_block(x, y, w, h, title, subtitle, shape_text, color, text_color='white'):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                           ec="none", fc=color, zorder=3)
        ax.add_patch(p)
        ax.text(x, y + h*0.22, title, fontsize=10.5, fontweight='bold', ha='center', va='center', 
                color=text_color, fontfamily='sans-serif', zorder=4)
        if subtitle:
            ax.text(x, y - h*0.04, subtitle, fontsize=8.5, ha='center', va='center', 
                    color=text_color, fontfamily='sans-serif', zorder=4)
        if shape_text:
            ax.text(x, y - h*0.30, shape_text, fontsize=8, fontweight='semibold', ha='center', va='center', 
                    color='#FEFCBF' if text_color == 'white' else '#742A2A', fontfamily='monospace', zorder=4)

    # Helper function for arrows
    def draw_arrow(x1, y1, x2, y2, label=None, color='#718096', style='->', ls='-', lw=1.8, label_side='right', label_offset=0.25):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                   shrinkA=4, shrinkB=4, mutation_scale=14), zorder=2)
        if label:
            mx, my = (x1 + x2)/2, (y1 + y2)/2
            if label_side == 'right':
                ax.text(mx + label_offset, my, label, fontsize=8, color=color, fontweight='bold', ha='left', va='center')
            elif label_side == 'left':
                ax.text(mx - label_offset, my, label, fontsize=8, color=color, fontweight='bold', ha='right', va='center')
            elif label_side == 'top':
                ax.text(mx, my + label_offset, label, fontsize=8, color=color, fontweight='bold', ha='center', va='bottom')
            elif label_side == 'bottom':
                ax.text(mx, my - label_offset, label, fontsize=8, color=color, fontweight='bold', ha='center', va='top')

    # Positions
    # Encoder X = 3.0, Decoder X = 13.0
    x_enc = 3.0
    x_dec = 13.0
    
    y_l1 = 7.7   # Level 1 (256x256)
    y_l2 = 5.7   # Level 2 (128x128)
    y_l3 = 3.7   # Level 3 (64x64)
    y_btn = 1.6  # Bottleneck Level 4 (32x32)

    # 1. INPUT
    draw_block(x_enc, 8.75, 2.8, 0.65, "Input Multi-Slice Tensor", "5 contiguous axial slices", "5 × 256 × 256", '#4A5568')
    draw_arrow(x_enc, 8.42, x_enc, y_l1 + 0.45, "in_ch = 5")

    # 2. ENCODER LEVELS
    # Level 1: inc
    draw_block(x_enc, y_l1, 3.2, 0.9, "Level 1: inc", "DoubleConv(5 → 16)", "16 × 256 × 256", c_enc)
    draw_arrow(x_enc, y_l1 - 0.45, x_enc, y_l2 + 0.45, "MaxPool 2×2 (stride 2)", label_side='right')

    # Level 2: d1
    draw_block(x_enc, y_l2, 3.2, 0.9, "Level 2: d1", "DoubleConv(16 → 32)", "32 × 128 × 128", c_enc)
    draw_arrow(x_enc, y_l2 - 0.45, x_enc, y_l3 + 0.45, "MaxPool 2×2 (stride 2)", label_side='right')

    # Level 3: d2
    draw_block(x_enc, y_l3, 3.2, 0.9, "Level 3: d2", "DoubleConv(32 → 64)", "64 × 64 × 64", c_enc)
    draw_arrow(x_enc, y_l3 - 0.45, 8.0, y_btn + 0.45, "MaxPool 2×2 (stride 2)", label_side='left', label_offset=0.1)

    # Level 4: Bottleneck d3
    draw_block(8.0, y_btn, 3.4, 0.9, "Bottleneck: d3", "DoubleConv(64 → 128)", "128 × 32 × 32", c_btn)
    draw_arrow(8.0, y_btn + 0.45, x_dec, y_l3 - 0.45, "ConvTranspose2d (128 → 64)", label_side='right', label_offset=0.1)

    # 3. DECODER LEVELS
    # Level 3: c1
    draw_block(x_dec, y_l3, 3.2, 0.9, "Decoder 1: c1", "DoubleConv(128 → 64)", "64 × 64 × 64", c_dec)
    draw_arrow(x_dec, y_l3 + 0.45, x_dec, y_l2 - 0.45, "ConvTranspose2d (64 → 32)", label_side='left')

    # Level 2: c2
    draw_block(x_dec, y_l2, 3.2, 0.9, "Decoder 2: c2", "DoubleConv(64 → 32)", "32 × 128 × 128", c_dec)
    draw_arrow(x_dec, y_l2 + 0.45, x_dec, y_l1 - 0.45, "ConvTranspose2d (32 → 16)", label_side='left')

    # Level 1: c3
    draw_block(x_dec, y_l1, 3.2, 0.9, "Decoder 3: c3", "DoubleConv(32 → 16)", "16 × 256 × 256", c_dec)

    # 4. SKIP CONNECTIONS
    # Skip L1: inc -> c3
    draw_arrow(x_enc + 1.6, y_l1, x_dec - 1.6, y_l1, "Skip Connection 1: 16 channels (copy & concat)", color=c_skip, ls='--', lw=2.2, label_side='top', label_offset=0.15)
    # Skip L2: d1 -> c2
    draw_arrow(x_enc + 1.6, y_l2, x_dec - 1.6, y_l2, "Skip Connection 2: 32 channels (copy & concat)", color=c_skip, ls='--', lw=2.2, label_side='top', label_offset=0.15)
    # Skip L3: d2 -> c1
    draw_arrow(x_enc + 1.6, y_l3, x_dec - 1.6, y_l3, "Skip Connection 3: 64 channels (copy & concat)", color=c_skip, ls='--', lw=2.2, label_side='top', label_offset=0.15)

    # 5. OUTPUT HEAD
    draw_arrow(x_dec, y_l1 + 0.45, x_dec, 8.65, "1×1 Conv (16 → 1)", label_side='left')
    draw_block(x_dec, 8.85, 3.2, 0.8, "Regression Head: outc", "Conv2d(16 → 1, 1×1) | Bias=2.38mm", "1 × 256 × 256 (Thickness mm)", c_head)

    # 6. LOSS & EVALUATION BOX
    p_loss = FancyBboxPatch((6.0, 4.4), 4.0, 2.6, boxstyle="round,pad=0.1,rounding_size=0.2",
                            ec="#CBD5E0", fc="#EDF2F7", lw=1.5, zorder=1)
    ax.add_patch(p_loss)
    ax.text(8.0, 6.6, "Optimization & Loss Gating", fontsize=11, fontweight='bold', ha='center', va='center', color='#2D3748')
    ax.text(8.0, 6.15, "Masked L1 Loss Function:", fontsize=9.5, fontweight='bold', ha='center', va='center', color='#4A5568')
    ax.text(8.0, 5.75, r"$\mathcal{L}_{L1} = \frac{\sum_{\mathbf{x}} M(\mathbf{x}) \cdot |\hat{Y}(\mathbf{x}) - Y(\mathbf{x})|}{\sum_{\mathbf{x}} M(\mathbf{x})}$", 
            fontsize=11, ha='center', va='center', color='#1A202C')
    ax.text(8.0, 5.25, "• Evaluated strictly on cortical ribbon ($M > 0$)\n• AdamW Optimizer (lr=1e-3, cosine decay)\n• Zero loss computed on air/skull/white matter", 
            fontsize=8.5, ha='center', va='center', color='#4A5568')

    # Legend at bottom
    ax.plot([1.5, 2.2], [0.6, 0.6], color=c_enc, lw=6)
    ax.text(2.4, 0.6, "Encoder Blocks", fontsize=9, va='center', color='#2D3748', fontweight='semibold')

    ax.plot([4.8, 5.5], [0.6, 0.6], color=c_btn, lw=6)
    ax.text(5.7, 0.6, "Bottleneck", fontsize=9, va='center', color='#2D3748', fontweight='semibold')

    ax.plot([7.8, 8.5], [0.6, 0.6], color=c_dec, lw=6)
    ax.text(8.7, 0.6, "Decoder Blocks", fontsize=9, va='center', color='#2D3748', fontweight='semibold')

    ax.plot([10.8, 11.5], [0.6, 0.6], color=c_skip, lw=2.5, ls='--')
    ax.text(11.7, 0.6, "Skip Connections", fontsize=9, va='center', color='#2D3748', fontweight='semibold')

    ax.plot([13.7, 14.4], [0.6, 0.6], color=c_head, lw=6)
    ax.text(14.6, 0.6, "Regression Head", fontsize=9, va='center', color='#2D3748', fontweight='semibold')

    plt.tight_layout()
    out1 = 'final_project_/unet_2_5d_architecture.png'
    out2 = 'slides/unet_2_5d_architecture.png'
    plt.savefig(out1, dpi=300, bbox_inches='tight')
    plt.savefig(out2, dpi=300, bbox_inches='tight')
    print(f"Saved architecture diagrams to {out1} and {out2}")

if __name__ == '__main__':
    create_unet_diagram()

