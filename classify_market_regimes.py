import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', default='france_day_ahead_daily.csv')
    parser.add_argument('--quantile', type=float, default=0.5)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()

    if not 0 < args.quantile < 1:
        parser.error('Le quantile doit être compris entre 0 et 1.')

    # Paramètres identiques au main.cpp actuel.
    L, H, rte_lookback = 60, 7, 7
    cutoff = pd.Timestamp('2025-01-01')
    validation_fraction = 0.2

    df = pd.read_csv(
        args.csv, parse_dates=['Date']
    ).sort_values('Date').reset_index(drop=True)

    df['Price'] = pd.to_numeric(df['Price'], errors='raise')

    if not np.isfinite(df.Price).all() or df.Date.isna().any():
        raise ValueError('Dates ou prix invalides.')

    if not df.Date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            'Dates manquantes ou dupliquées : vérifier le CSV.'
        )

    available = int((df.Date < cutoff).sum())
    train_end = int((1 - validation_fraction) * available)

    prices = df.Price.to_numpy()
    rows = []

    for i in range(max(L, rte_lookback), len(df)-H+1):

        if i+H <= train_end:
            split = 'train'

        elif i >= train_end and i+H <= available:
            split = 'validation'

        elif i >= available:
            split = 'test'

        else:
            continue  # Pas de cible à cheval sur deux ensembles.

        vol = np.std(np.diff(prices[i:i+H]), ddof=1)

        rows.append((
            df.Date.iloc[i],
            df.Date.iloc[i+H-1],
            vol,
            split
        ))

    windows = pd.DataFrame(
        rows,
        columns=['TargetStart', 'TargetEnd', 'Volatility', 'Split']
    )

    train = windows.loc[
        windows.Split == 'train', 'Volatility'
    ]

    if train.empty:
        raise ValueError('Aucune fenêtre d’entraînement.')

    K = float(train.quantile(args.quantile))

    windows['Regime'] = (windows.Volatility > K).astype(int)
    windows['Threshold'] = K

    print('Quantiles des volatilités TRAIN (EUR/MWh) :')
    print(train.quantile([.25, .5, .6, .75, .9]).to_string())

    print(f'\nSeuil K = {K:.8f} EUR/MWh')

    print(
        pd.crosstab(windows.Split, windows.Regime)
        .rename(columns={0: 'Calme', 1: 'Turbulent'})
    )

    windows.to_csv(
        'market_regimes.csv',
        index=False,
        date_format='%Y-%m-%d'
    )

    Path('regime_threshold.txt').write_text(f'{K:.17g}\n')

    # Les graphiques de sélection du seuil excluent le test 2025.
    dev = windows[windows.Split != 'test']

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 11), constrained_layout=True
    )

    axes[0].hist(train, bins=35, edgecolor='white')

    axes[0].axvline(
        K,
        color='black',
        linestyle='--',
        label=f'Seuil = {K:.2f}'
    )

    axes[0].set(
        title='Distribution des volatilités — entraînement',
        xlabel='EUR/MWh',
        ylabel='Fenêtres'
    )

    axes[0].legend()

    axes[1].plot(
        dev.TargetStart,
        dev.Volatility,
        linewidth=1
    )

    axes[1].axhline(K, color='black', linestyle='--')

    axes[1].axvline(
        df.Date.iloc[train_end],
        color='gray',
        linestyle=':',
        label='Début validation'
    )

    axes[1].set(
        title='Volatilité des 7 jours cibles',
        ylabel='EUR/MWh'
    )

    axes[1].legend()

    axes[2].plot(
        df.Date.iloc[:available],
        prices[:available],
        color='gray',
        alpha=.5
    )

    for regime, color, label in [
        (0, 'green', 'Calme'),
        (1, 'red', 'Turbulent')
    ]:

        dates = dev.loc[
            dev.Regime == regime, 'TargetStart'
        ]

        axes[2].scatter(
            dates,
            df.set_index('Date').loc[dates, 'Price'],
            s=9,
            color=color,
            label=label
        )

    axes[2].set(
        title='Prix au début de chaque fenêtre, colorés selon son régime cible',
        ylabel='EUR/MWh'
    )

    axes[2].legend()

    fig.savefig('market_regimes.png', dpi=150)

    print(
        '\nFichiers créés : market_regimes.csv, '
        'regime_threshold.txt, market_regimes.png'
    )

    if not args.no_show:
        plt.show()

    plt.close(fig)


if __name__ == '__main__':
    main()