# ═══════════════════════════════════════════════════════════
#  FUNCION DIBUJO DE CAMPO (matplotlib)
# ═══════════════════════════════════════════════════════════

def draw_pitch(ax, lm=None, am=None, alpha_lines=1.0):
    lm = lm or L_M
    am = am or A_M
    ax.set_facecolor(GRASS_DARK)
    ax.set_xlim(-1, lm + 1)
    ax.set_ylim(am + 1, -1)
    ax.set_aspect('equal')
    ax.axis('off')

    stripe_w = lm / 12
    for i in range(12):
        c = GRASS_LIGHT if i % 2 == 0 else GRASS_DARK
        ax.add_patch(Rectangle((i * stripe_w, 0), stripe_w, am, color=c, zorder=0))

    kw = dict(color=LINE_COLOR, lw=1.4, zorder=2, alpha=alpha_lines)

    def line(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], **kw)
    def rect(x, y, w, h):
        ax.add_patch(Rectangle((x, y), w, h, fill=False,
                                edgecolor=LINE_COLOR, lw=1.4, zorder=2,
                                alpha=alpha_lines))
    def circle(cx, cy, r):
        ax.add_patch(Circle((cx, cy), r, fill=False,
                             edgecolor=LINE_COLOR, lw=1.4, zorder=2,
                             alpha=alpha_lines))
    def dot(cx, cy, r=0.4):
        ax.add_patch(Circle((cx, cy), r, color=LINE_COLOR, zorder=3,
                             alpha=alpha_lines))
    def arc(cx, cy, r, t1, t2):
        ax.add_patch(Arc((cx, cy), r*2, r*2, angle=0,
                         theta1=t1, theta2=t2,
                         color=LINE_COLOR, lw=1.4, zorder=2,
                         alpha=alpha_lines))

    rect(0, 0, lm, am)
    line(lm/2, 0, lm/2, am)
    circle(lm/2, am/2, 9.15)
    dot(lm/2, am/2, 0.35)

    for side, x0 in [('L', 0), ('R', lm)]:
        rect(x0 if side == 'L' else x0 - 16.5, am/2 - 40.32/2, 16.5, 40.32)
        rect(x0 if side == 'L' else x0 - 5.5,  am/2 - 18.32/2, 5.5,  18.32)
        px_ = 11 if side == 'L' else lm - 11
        dot(px_, am/2, 0.35)
        a1, a2 = (-53, 53) if side == 'L' else (127, 233)
        arc(px_, am/2, 9.15, a1, a2)

    for cx, cy, t1, t2 in [(0,0,0,90),(lm,0,90,180),(0,am,270,360),(lm,am,180,270)]:
        arc(cx, cy, 1, t1, t2)

    gw = 7.32 / 2
    for xg, xd in [(0, -2), (lm, lm + 2)]:
        ax.add_patch(Rectangle((min(xg, xd), am/2 - gw), 2, 2*gw,
                               fill=True, facecolor='#aaa',
                               edgecolor=LINE_COLOR, lw=1.4, zorder=2,
                               alpha=alpha_lines))
