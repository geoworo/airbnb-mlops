import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

def calculate_stats(df, col, label=None):
    stats = {}
    if label:
        stats['data'] = label
    stats.update({
        'rows': [len(df)],
        'mean': [df[col].mean()],
        'median': [df[col].median()],
        'max': [df[col].max()],
        'min': [df[col].min()]
    })
    return pd.DataFrame(stats)

def visualise_stats(df, col, label, base_df=None):
    fig, ax = plt.subplots()
    ax.grid(color='#FAFAFA', alpha=0.1)
    ax.hist(df.price, bins=30, alpha=1, color='#008080', label=label)
    if base_df is not None:
        ax.hist(base.price, bins=200, alpha=0.2, color="#FFDA8A", label='обучающая выборка')
    ax.set_title('Распределение цен в выборке', color='#FAFAFA')
    ax.set_xlabel('цена', color='#FAFAFA')
    ax.set_ylabel('количество, log-шкала', color='#FAFAFA')
    ax.tick_params(axis='x', color='#FAFAFA', labelcolor='#FAFAFA')
    ax.tick_params(axis='y', color='#FAFAFA', labelcolor='#FAFAFA')
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    ax.set_yscale('log')
    ax.legend(framealpha=0.3)
    plt.xlim(0, df[col].max())
    plt.tight_layout()
    st.pyplot(fig)

def visualise_stats_box(df, col, label, base_df=None):
    fig, ax = plt.subplots()
    data = [base_df[col]] if base_df is not None else []
    labels = ['обучающая выборка'] if base_df is not None else []
    data.append(df[col])
    labels.append(label)
    ax.grid(color='#FAFAFA', alpha=0.1)
    ax.boxplot(data, tick_labels=labels, patch_artist=True,
               boxprops=dict(facecolor='#008080', edgecolor='#FAFAFA'),
                whiskerprops=dict(color='#FAFAFA'),
                capprops=dict(color='#FAFAFA'),
                medianprops=dict(color='#FFDA8A'),
                flierprops=dict(marker='o', markerfacecolor='#FAFAFA',
                markeredgecolor='#FAFAFA', alpha=0.1, markersize=4))
    ax.set_title('Boxplot распределений', color='#FAFAFA')
    ax.set_xlabel('выборка', color='#FAFAFA')
    ax.set_ylabel('цена, log-шкала ', color='#FAFAFA')
    ax.tick_params(axis='x', color='#FAFAFA', labelcolor='#FAFAFA')
    ax.tick_params(axis='y', color='#FAFAFA', labelcolor='#FAFAFA')
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    ax.set_yscale('log')
    plt.tight_layout()
    st.pyplot(fig)

dir = Path(__file__).resolve().parent
path = dir.parent / 'data' / 'train.csv'
base = pd.read_csv(path)

st.set_page_config(page_title='Анализ предсказаний', layout='centered')
st.title('Анализ предсказаний')
st.write('Загрузите сsv-файл с предсказаниями чтобы увидеть статистику и визуализации.')

file = st.file_uploader('csv-файл', type=['csv'])
if file is not None:
    df = pd.read_csv(file)
    with st.expander('Загруженные данные'):
        st.dataframe(df)
    st.header('Загруженная выборка')
    stats = pd.concat([calculate_stats(df, 'price', 'new'), calculate_stats(base, 'price', 'base')], ignore_index=True)
    st.dataframe(stats)
    visualise_stats(df, 'price', 'загруженная выборка', base)
    visualise_stats_box(df, 'price', 'загруженная выборка', base)


st.header('Обучающая выборка')
visualise_stats(base, 'price', label='обучающая выборка')
st.dataframe(calculate_stats(df=base, col='price'))