# ═══════════════════════════════════════════════════════════
#  PRESION E INTENSIDAD DEFENSIVA
#  Pressing index · PPDA aproximado · Linea de pressing
# ═══════════════════════════════════════════════════════════

# ── Pressing index por frame ──────────────────────────────
def _pressing_index(df_k, df_b, press_dist=PRESS_DIST):
    """
    Para cada frame con balon, cuenta cuantos defensores del
    equipo sin posesion estan a menos de press_dist metros del
    portador estimado (jugador mas cercano al balon).

    Devuelve DataFrame: {frame, time_s, possession, press_count, press_index}
    press_index = press_count / n_players_team (0-1)
    """
    if len(df_b) == 0:
        print("Sin datos de balon — pressing index no disponible.")
        return pd.DataFrame()

    rows = []
    for _, ball_row in df_b.iterrows():
        frame = ball_row['frame']
        bx, by = ball_row['x_m'], ball_row['y_m']
        df_f  = df_k[df_k['frame'] == frame]
        if len(df_f) == 0:
            continue

        # Equipo con posesion: el mas cercano al balon
        df_f = df_f.copy()
        df_f['d_ball'] = np.sqrt(
            (df_f['x_m'] - bx)**2 + (df_f['y_m'] - by)**2)
        nearest = df_f.loc[df_f['d_ball'].idxmin(), 'cls']
        possess = 'home' if nearest in TEAM_HOME else 'away'

        # Equipo defensor
        defend_cls = TEAM_AWAY if possess == 'home' else TEAM_HOME
        defenders  = df_f[df_f['cls'].isin(defend_cls)]
        if len(defenders) == 0:
            continue

        # Cuantos defensores presionan (< press_dist del balon)
        pressing = defenders[defenders['d_ball'] < press_dist]
        n_press  = len(pressing)
        n_def    = len(defenders)
        rows.append({
            'frame':        frame,
            'time_s':       ball_row['time_s'],
            'possession':   possess,
            'press_count':  n_press,
            'press_index':  round(n_press / n_def, 3) if n_def else 0,
            'n_defenders':  n_def,
        })
    return pd.DataFrame(rows)


df_press = _pressing_index(df_known, df_ball)

if len(df_press) == 0:
    print("Sin datos de pressing (se necesita deteccion de balon).")
    print("Mostrando estadisticas de distancia inter-equipo como alternativa.")

    # Alternativa sin balon: distancia media entre equipos
    def _interteam_dist(df_k):
        rows = []
        for frame, grp in df_k.groupby('frame'):
            home = grp[grp['cls'].isin(TEAM_HOME)][['x_m', 'y_m']].values
            away = grp[grp['cls'].isin(TEAM_AWAY)][['x_m', 'y_m']].values
            if len(home) == 0 or len(away) == 0:
                continue
            from scipy.spatial.distance import cdist as _cdist
            D = _cdist(home, away)
            rows.append({'frame': frame,
                         'time_s': grp['time_s'].iloc[0],
                         'mean_dist': round(D.mean(), 2),
                         'min_dist': round(D.min(), 2)})
        return pd.DataFrame(rows)

    df_interdist = _interteam_dist(df_known)
    if len(df_interdist):
        fig, ax = plt.subplots(figsize=(13, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(DARK_BG)
        for sp in ax.spines.values(): sp.set_color('#333')
        ax.plot(df_interdist['time_s'], df_interdist['mean_dist'],
                color='#22c55e', lw=1.5, label='Dist media inter-equipo')
        ax.plot(df_interdist['time_s'], df_interdist['min_dist'],
                color='#f59e0b', lw=1.2, ls='--', label='Dist min inter-equipo')
        ax.fill_between(df_interdist['time_s'], df_interdist['min_dist'],
                        df_interdist['mean_dist'], alpha=0.1, color='#22c55e')
        ax.set_xlabel('Tiempo (s)', color='#aaa')
        ax.set_ylabel('Distancia (m)', color='#aaa')
        ax.tick_params(colors='#aaa')
        ax.grid(alpha=0.15, color='#555')
        ax.legend(fontsize=9, facecolor='#1a1a2e', labelcolor='white',
                  edgecolor='#333', framealpha=0.8)
        ax.set_title('Distancia inter-equipo (proxy de pressing)',
                     color='white', fontsize=10, fontweight='bold')
        fig.suptitle('Intensidad defensiva (sin balon detectado)',
                     color='white', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()
        print(f"\nDistancia inter-equipo media: {df_interdist['mean_dist'].mean():.1f} m")

else:
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.patch.set_facecolor(DARK_BG)

    for ax in axes:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors='#aaa')
        ax.grid(alpha=0.15, color='#555')
        for sp in ax.spines.values(): sp.set_color('#333')

    # Panel 1: pressing index suavizado
    roll = df_press['press_index'].rolling(15, min_periods=1, center=True).mean()
    axes[0].fill_between(df_press['time_s'], roll, alpha=0.3, color='#ef4444')
    axes[0].plot(df_press['time_s'], roll, color='#ef4444', lw=1.5)
    axes[0].axhline(roll.mean(), color='white', lw=1, ls='--',
                    label=f'Media: {roll.mean():.2f}')
    axes[0].set_ylabel('Pressing index\n(0-1)', color='#aaa')
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                   edgecolor='#333')
    axes[0].set_title('Pressing index en el tiempo', color='white',
                      fontsize=10, fontweight='bold')

    # Panel 2: posesion estimada
    home_pos = df_press[df_press['possession'] == 'home']['time_s']
    away_pos = df_press[df_press['possession'] == 'away']['time_s']
    axes[1].scatter(home_pos, np.ones(len(home_pos)) * 1,
                    color=COLOR_MAP['player_home'], s=8, alpha=0.6,
                    label='Local con balon')
    axes[1].scatter(away_pos, np.ones(len(away_pos)) * 0,
                    color=COLOR_MAP['player_away'], s=8, alpha=0.6,
                    label='Visitante con balon')
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['Visitante', 'Local'], color='#aaa')
    axes[1].set_xlabel('Tiempo (s)', color='#aaa')
    axes[1].legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                   edgecolor='#333')
    axes[1].set_title('Posesion estimada (jugador mas cercano al balon)',
                      color='white', fontsize=10, fontweight='bold')

    fig.suptitle('Analisis de pressing e intensidad defensiva',
                 color='white', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()

    poss_home = (df_press['possession'] == 'home').mean()
    print(f"\n── Posesion estimada ──")
    print(f"  Local    : {poss_home*100:.1f}%")
    print(f"  Visitante: {(1-poss_home)*100:.1f}%")
    print(f"\n── Pressing index medio (equipo defensor) ──")
    print(f"  Global: {df_press['press_index'].mean():.3f}")
