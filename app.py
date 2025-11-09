import re
import pandas as pd
import numpy as np

import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------
# Helpers
# ---------------------------
def parse_price(x):
    """
    Normaliza valores de preço que possam vir como strings com 'R$', pontos, vírgulas, espaços etc.
    Ex: "R$ 1.234,56" -> 1234.56 (float)
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    s = re.sub(r'[^\d,.\-]', '', s)  # remove tudo que não é dígito, vírgula, ponto ou sinal
    # tratar formato com vírgula decimal e pontos de milhar
    if s.count(',') == 1 and s.count('.') > 0:
        s = s.replace('.', '').replace(',', '.')
    else:
        s = s.replace(',', '')
    try:
        return float(s)
    except:
        return np.nan

# ---------------------------
# Leitura e preparação dos dados
# ---------------------------
DF_PATH = "ecommerce_estatistica.csv"

# Ler CSV. Se houver problemas de encoding, ajuste para 'latin1' ou outro encoding.
df = pd.read_csv(DF_PATH, encoding='utf-8', low_memory=False)

# Preservar cópia original para referência (boas práticas)
df_original = df.copy()

# Remover duplicatas
df = df.drop_duplicates().reset_index(drop=True)

# Normalizar Preço (caso seja string)
if 'Preço' in df.columns:
    if df['Preço'].dtype == object:
        df['Preço'] = df['Preço'].apply(parse_price)
else:
    raise ValueError("Coluna 'Preço' não encontrada no CSV. Verifique o nome exato da coluna.")

# Normalizar/renomear coluna de quantidade caso necessário
if 'Qtd_Vendidos_Cod' not in df.columns and 'Qtd_Vendidos' in df.columns:
    df['Qtd_Vendidos_Cod'] = df['Qtd_Vendidos']

# Criar Receita_Estimada se for possível
if 'Receita_Estimada' not in df.columns and 'Preço' in df.columns and 'Qtd_Vendidos_Cod' in df.columns:
    df['Receita_Estimada'] = df['Preço'] * df['Qtd_Vendidos_Cod']

# Tratamentos rápidos
df['Marca'] = df['Marca'].fillna('Desconhecido') if 'Marca' in df.columns else 'Desconhecido'
if 'Temporada' in df.columns:
    df['Temporada'] = df['Temporada'].fillna('Desconhecido')
# converter colunas numéricas para numeric (se necessário)
for col in ['Nota', 'N_Avaliações', 'Desconto']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Transformações úteis
df['Preço_log1p'] = np.log1p(df['Preço'].clip(lower=0))
df['Qtd_log1p'] = np.log1p(df['Qtd_Vendidos_Cod'].clip(lower=0))

# ---------------------------
# Funções que constroem as figuras
# ---------------------------
def fig_hist_price(dff):
    """Histograma de Preços"""
    return px.histogram(dff, x='Preço', nbins=40, title='Histograma — Distribuição de Preços') \
             .update_layout(xaxis_title='Preço', yaxis_title='Frequência')

def fig_scatter_price_qty(dff, trendline=False):
    """Scatter preço x quantidade (opcional com trendline)"""
    if trendline:
        # trendline='ols' usa statsmodels se instalado
        fig = px.scatter(dff, x='Preço', y='Qtd_Vendidos_Cod', trendline='ols',
                         title='Dispersão — Preço vs Quantidade Vendida (com trendline)')
    else:
        fig = px.scatter(dff, x='Preço', y='Qtd_Vendidos_Cod',
                         title='Dispersão — Preço vs Quantidade Vendida')
    fig.update_layout(xaxis_title='Preço', yaxis_title='Qtd Vendida (Cod)')
    return fig

def fig_heatmap_corr(dff):
    """Heatmap de correlação entre variáveis numéricas selecionadas"""
    num_list = [c for c in ['Nota','N_Avaliações','Desconto','Preço','Qtd_Vendidos_Cod','Receita_Estimada'] if c in dff.columns]
    if len(num_list) < 2:
        return go.Figure()
    corr = dff[num_list].corr().round(2)
    heat = go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale='RdBu', zmin=-1, zmax=1)
    fig = go.Figure(data=[heat])
    fig.update_layout(title='Mapa de Calor — Correlação entre variáveis numéricas')
    return fig

def fig_bar_top_brands(dff):
    """Bar chart Top 10 marcas por quantidade vendida"""
    if 'Marca' not in dff.columns or 'Qtd_Vendidos_Cod' not in dff.columns:
        return go.Figure()
    top = dff.groupby('Marca')['Qtd_Vendidos_Cod'].sum().sort_values(ascending=False).head(10).reset_index()
    return px.bar(top, x='Qtd_Vendidos_Cod', y='Marca', orientation='h', title='Top 10 Marcas por Quantidade Vendida') \
             .update_layout(xaxis_title='Qtd Vendida (Cod)', yaxis_title='Marca')

def fig_pie_seasons(dff):
    """Pizza com participação das 5 principais temporadas na receita estimada"""
    if 'Temporada' in dff.columns and 'Receita_Estimada' in dff.columns:
        top = dff.groupby('Temporada')['Receita_Estimada'].sum().sort_values(ascending=False).head(5)
        return px.pie(values=top.values, names=top.index, title='Participação das 5 principais Temporadas na Receita Estimada', hole=0.3)
    return go.Figure()

def fig_density_ratings(dff):
    """Densidade das notas (avaliações) usando histograma normalizado"""
    if 'Nota' in dff.columns:
        fig = px.histogram(dff, x='Nota', nbins=20, histnorm='probability density', title='Densidade — Notas de Avaliação')
        fig.update_traces(opacity=0.75)
        fig.update_layout(xaxis_title='Nota', yaxis_title='Densidade')
        return fig
    return go.Figure()

def fig_regression(dff):
    """Regressão (exibe scatter com linha de regressão usando trendline se disponível)"""
    if 'Preço_log1p' in dff.columns and 'Qtd_log1p' in dff.columns:
        fig = px.scatter(dff, x='Preço_log1p', y='Qtd_log1p', trendline='ols', title='Regressão Linear — log(Preço) vs log(Qtd)')
        fig.update_layout(xaxis_title='log(1 + Preço)', yaxis_title='log(1 + Qtd_Vendidos_Cod)')
        return fig
    else:
        fig = px.scatter(dff, x='Preço', y='Qtd_Vendidos_Cod', trendline='ols', title='Regressão Linear — Preço vs Qtd')
        fig.update_layout(xaxis_title='Preço', yaxis_title='Qtd_Vendidos_Cod')
        return fig

# ---------------------------
# Instanciar Dash
# ---------------------------
app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server

# Layout com dropdown para seleção de marca (interatividade simples)
app.layout = html.Div([
    html.H1("Dashboard — Análise E-commerce", style={'textAlign': 'center'}),
    html.P("Visualização interativa dos gráficos do projeto. Escolha uma marca para filtrar os gráficos."),
    html.Div([
        html.Label("Escolha uma Marca (opcional):"),
        dcc.Dropdown(id='marca-dropdown',
                     options=[{'label': m, 'value': m} for m in sorted(df['Marca'].unique())],
                     placeholder='Todas as marcas',
                     multi=False,
                     style={'width': '60%'}),
    ], style={'padding': '10px'}),
    html.Div([
        dcc.Graph(id='hist-price', figure=fig_hist_price(df)),
    ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
    html.Div([
        dcc.Graph(id='scatter-price-qty', figure=fig_scatter_price_qty(df)),
    ], style={'width': '48%', 'display': 'inline-block'}),
    html.Div([
        dcc.Graph(id='heatmap-corr', figure=fig_heatmap_corr(df)),
    ], style={'width': '48%', 'display': 'inline-block'}),
    html.Div([
        dcc.Graph(id='bar-top-brands', figure=fig_bar_top_brands(df)),
    ], style={'width': '48%', 'display': 'inline-block'}),
    html.Div([
        dcc.Graph(id='pie-seasons', figure=fig_pie_seasons(df)),
    ], style={'width': '48%', 'display': 'inline-block'}),
    html.Div([
        dcc.Graph(id='density-ratings', figure=fig_density_ratings(df)),
    ], style={'width': '48%', 'display': 'inline-block'}),
    html.Div([
        dcc.Graph(id='regression-plot', figure=fig_regression(df)),
    ], style={'width': '100%', 'display': 'inline-block'}),
    # callbacks
    dcc.Store(id='store-data'),
], style={'maxWidth': '1200px', 'margin': '0 auto'})

# Callback para atualizar gráficos conforme seleção de marca
@app.callback(
    Output('hist-price', 'figure'),
    Output('scatter-price-qty', 'figure'),
    Output('bar-top-brands', 'figure'),
    Output('pie-seasons', 'figure'),
    Output('density-ratings', 'figure'),
    Input('marca-dropdown', 'value')
)
def update_figures(selected_marca):
    dff = df.copy()
    if selected_marca:
        dff = dff[dff['Marca'] == selected_marca]
    hist = fig_hist_price(dff)
    scatter = fig_scatter_price_qty(dff)
    bar = fig_bar_top_brands(dff)
    pie = fig_pie_seasons(dff)
    density = fig_density_ratings(dff)
    return hist, scatter, bar, pie, density

# Executa servidor
if __name__ == "__main__":
    # Execução local com modo de debug (hot-reload)
    app.run(debug=True, port=8050)

