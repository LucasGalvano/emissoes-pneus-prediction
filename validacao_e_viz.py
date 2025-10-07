import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import shap
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo dos gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("VALIDAÇÃO E VISUALIZAÇÃO - ML PARA OTIMIZAÇÃO DE PNEUS")
print("="*80)

# --- 1. CARREGAR DADOS ---
df = pd.read_csv("dataset_pneus_ml_v2.csv", sep=";")

COLUNAS_DROP = [
    "lote_id", "emissao_negro_fumo_kg", "emissao_fabricacao_kg", 
    "emissao_materiais_kg", "emissao_total_lote_kg",
    "rolling_resistance_coef", "indice_abrasao", "vida_util_estimada_km"
]

X = df.drop(columns=COLUNAS_DROP)
X_encoded = pd.get_dummies(X, drop_first=True)

# Targets
y_emissao = df["emissao_total_lote_kg"]
y_abrasao = df["indice_abrasao"]
y_rrc = df["rolling_resistance_coef"]
y_vida = df["vida_util_estimada_km"]

# --- 2. VALIDAÇÃO CRUZADA RIGOROSA ---
print("\n" + "="*80)
print("VALIDAÇÃO CRUZADA (5-FOLD)")
print("="*80)

model_emissao = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_abrasao = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_rrc = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_vida = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)

# Cross-validation para cada modelo
def avaliar_modelo(model, X, y, nome_target):
    # MAE via cross-validation
    cv_mae = -cross_val_score(model, X, y, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
    
    # R² via cross-validation
    cv_r2 = cross_val_score(model, X, y, cv=5, scoring='r2', n_jobs=-1)
    
    # Treinar modelo final para análise
    model.fit(X, y)
    
    print(f"\n{nome_target}")
    print(f"MAE (CV):  {cv_mae.mean():.2f} ± {cv_mae.std():.2f}")
    print(f"R² (CV):   {cv_r2.mean():.3f} ± {cv_r2.std():.3f}")
    
    # Critério de sucesso do relatório: MAE ≤ 10% da média
    limite_mae = y.mean() * 0.10
    if cv_mae.mean() <= limite_mae:
        print(f"APROVADO - MAE {cv_mae.mean():.2f} ≤ {limite_mae:.2f} (10% da média)")
    else:
        print(f"ATENÇÃO - MAE {cv_mae.mean():.2f} > {limite_mae:.2f} (10% da média)")
    
    return model, cv_mae, cv_r2

model_emissao, cv_mae_emissao, cv_r2_emissao = avaliar_modelo(
    model_emissao, X_encoded, y_emissao, "Emissão CO2 (kg)"
)

model_abrasao, cv_mae_abrasao, cv_r2_abrasao = avaliar_modelo(
    model_abrasao, X_encoded, y_abrasao, "Índice de Abrasão"
)

model_rrc, cv_mae_rrc, cv_r2_rrc = avaliar_modelo(
    model_rrc, X_encoded, y_rrc, "Rolling Resistance Coefficient"
)

model_vida, cv_mae_vida, cv_r2_vida = avaliar_modelo(
    model_vida, X_encoded, y_vida, "Vida Útil (km)"
)

# --- 3. ANÁLISE SHAP (INTERPRETABILIDADE) ---
print("\n" + "="*80)
print("ANÁLISE SHAP - INTERPRETABILIDADE DO MODELO")
print("="*80)

# SHAP para modelo de emissões (mais importante)
print("\n⏳ Calculando valores SHAP (isso pode levar ~30 segundos)...")
explainer = shap.TreeExplainer(model_emissao)
shap_values = explainer.shap_values(X_encoded)

# Feature importance absoluta
feature_importance = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    'feature': X_encoded.columns,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

print("\nTOP 10 FEATURES MAIS IMPORTANTES (Emissões CO2):")
for idx, row in importance_df.head(10).iterrows():
    print(f"   {row['feature']:.<40} {row['importance']:.2f}")

# --- 4. VISUALIZAÇÕES ---
print("\n" + "="*80)
print("GERANDO VISUALIZAÇÕES")
print("="*80)

# Figura 1: Performance dos Modelos (Cross-Validation)
fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
fig1.suptitle('Performance dos Modelos - Validação Cruzada (5-Fold)', 
              fontsize=16, fontweight='bold')

modelos_info = [
    (cv_mae_emissao, cv_r2_emissao, "Emissão CO2 (kg)", axes[0, 0], "MAE"),
    (cv_mae_abrasao, cv_r2_abrasao, "Índice Abrasão", axes[0, 1], "MAE"),
    (cv_r2_emissao, cv_r2_emissao, "Emissão CO2", axes[1, 0], "R²"),
    (cv_r2_abrasao, cv_r2_rrc, "Modelos Técnicos", axes[1, 1], "R²")
]

# MAE plots
axes[0, 0].boxplot([cv_mae_emissao], labels=['Emissão CO2'])
axes[0, 0].set_ylabel('MAE (kg CO2)')
axes[0, 0].set_title('Erro Absoluto - Emissões')
axes[0, 0].grid(alpha=0.3)

axes[0, 1].boxplot([cv_mae_abrasao, cv_mae_vida/500], 
                   labels=['Abrasão', 'Vida Útil/500'])
axes[0, 1].set_ylabel('MAE')
axes[0, 1].set_title('Erro Absoluto - Propriedades')
axes[0, 1].grid(alpha=0.3)

# R² plots
axes[1, 0].bar(['Emissão', 'Abrasão', 'RRC', 'Vida Útil'], 
               [cv_r2_emissao.mean(), cv_r2_abrasao.mean(), 
                cv_r2_rrc.mean(), cv_r2_vida.mean()],
               color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'])
axes[1, 0].set_ylabel('R² Score')
axes[1, 0].set_ylim([0, 1])
axes[1, 0].set_title('Qualidade de Ajuste (R²)')
axes[1, 0].axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='Excelente (>0.8)')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# Comparação geral
metricas = ['Emissão CO2', 'Abrasão', 'RRC', 'Vida Útil']
r2_scores = [cv_r2_emissao.mean(), cv_r2_abrasao.mean(), 
             cv_r2_rrc.mean(), cv_r2_vida.mean()]
colors = ['#2ecc71' if r2 > 0.8 else '#f39c12' if r2 > 0.6 else '#e74c3c' 
          for r2 in r2_scores]

axes[1, 1].barh(metricas, r2_scores, color=colors)
axes[1, 1].set_xlabel('R² Score')
axes[1, 1].set_xlim([0, 1])
axes[1, 1].set_title('Comparação entre Modelos')
axes[1, 1].axvline(x=0.8, color='green', linestyle='--', alpha=0.5)
axes[1, 1].grid(alpha=0.3, axis='x')

for i, v in enumerate(r2_scores):
    axes[1, 1].text(v + 0.02, i, f'{v:.3f}', va='center')

plt.tight_layout()
plt.savefig('1_validacao_modelos.png', dpi=300, bbox_inches='tight')
print("✅ Salvo: 1_validacao_modelos.png")

# Figura 2: SHAP Feature Importance
fig2, ax = plt.subplots(figsize=(12, 8))
top_features = importance_df.head(15)
colors_shap = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))

bars = ax.barh(range(len(top_features)), top_features['importance'], color=colors_shap)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['feature'])
ax.set_xlabel('Importância Média Absoluta (SHAP)', fontsize=12)
ax.set_title('Top 15 Features - Impacto nas Emissões de CO2\n(Análise SHAP)', 
             fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.grid(alpha=0.3, axis='x')

# Adicionar valores nas barras
for i, (bar, val) in enumerate(zip(bars, top_features['importance'])):
    ax.text(val + 1, i, f'{val:.1f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('2_feature_importance_shap.png', dpi=300, bbox_inches='tight')
print("✅ Salvo: 2_feature_importance_shap.png")

# Figura 3: SHAP Summary Plot (mais detalhado)
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_encoded, max_display=15, show=False)
plt.title('Distribuição de Impacto das Features (SHAP)\nVermelho = Alto valor da feature | Azul = Baixo valor',
          fontsize=12, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('3_shap_summary_plot.png', dpi=300, bbox_inches='tight')
print("✅ Salvo: 3_shap_summary_plot.png")
plt.close()

# Figura 4: Curva de Pareto - Trade-off CO2 vs Abrasão
print("\nGerando curva de Pareto (simulação de 200 cenários)...")

# Gerar variações sistemáticas
n_scenarios = 200
pareto_results = []

for i in range(n_scenarios):
    cenario = X_encoded.mean().to_frame().T.copy()
    
    # Variar negro de fumo de -50% a +20%
    fator_negro = 0.5 + (i / n_scenarios) * 0.7
    cenario['massa_negro_fumo_kg'] *= fator_negro
    
    # Compensar com sílica (relação inversa)
    fator_silica = 1 + (1 - fator_negro) * 0.8
    cenario['massa_silica_kg'] *= fator_silica
    
    # Predições
    pred_emissao = model_emissao.predict(cenario)[0]
    pred_abrasao = model_abrasao.predict(cenario)[0]
    pred_rrc = model_rrc.predict(cenario)[0]
    
    pareto_results.append({
        'fator_negro': fator_negro,
        'emissao_co2': pred_emissao,
        'indice_abrasao': pred_abrasao,
        'rrc': pred_rrc
    })

pareto_df = pd.DataFrame(pareto_results)

# Identificar cenários viáveis (critérios do relatório)
base_emissao = pareto_df['emissao_co2'].max()
base_abrasao = pareto_df['indice_abrasao'].min()

pareto_df['reducao_co2_pct'] = ((pareto_df['emissao_co2'] - base_emissao) / base_emissao) * 100
pareto_df['aumento_abrasao_pct'] = ((pareto_df['indice_abrasao'] - base_abrasao) / base_abrasao) * 100
pareto_df['viavel'] = (pareto_df['reducao_co2_pct'] <= -10) & (pareto_df['aumento_abrasao_pct'] <= 5)

# Plot Pareto
fig4, ax = plt.subplots(figsize=(12, 8))

# Scatter plot com cores por viabilidade
scatter = ax.scatter(pareto_df['emissao_co2'], 
                    pareto_df['indice_abrasao'],
                    c=pareto_df['viavel'],
                    cmap='RdYlGn',
                    s=100,
                    alpha=0.6,
                    edgecolors='black',
                    linewidth=0.5)

# Linhas de referência
ax.axvline(x=base_emissao * 0.9, color='green', linestyle='--', 
           alpha=0.7, label='Meta: -10% CO2')
ax.axhline(y=base_abrasao * 1.05, color='red', linestyle='--', 
           alpha=0.7, label='Limite: +5% Abrasão')

# Destacar melhores cenários
viable_best = pareto_df[pareto_df['viavel']].nsmallest(3, 'emissao_co2')
for idx, row in viable_best.iterrows():
    ax.scatter(row['emissao_co2'], row['indice_abrasao'], 
              s=300, facecolors='none', edgecolors='blue', linewidth=3)
    ax.annotate(f"Cenário\nExcelente", 
               xy=(row['emissao_co2'], row['indice_abrasao']),
               xytext=(20, 20), textcoords='offset points',
               bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
               arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

ax.set_xlabel('Emissão CO2 (kg por lote)', fontsize=12, fontweight='bold')
ax.set_ylabel('Índice de Abrasão', fontsize=12, fontweight='bold')
ax.set_title('Curva de Pareto: Trade-off entre Sustentabilidade e Performance\n' + 
             f'✅ {pareto_df["viavel"].sum()} cenários viáveis encontrados (verde)',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

# Colorbar
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Viabilidade', rotation=270, labelpad=20)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(['Inviável', 'Viável'])

plt.tight_layout()
plt.savefig('4_curva_pareto_tradeoff.png', dpi=300, bbox_inches='tight')
print("✅ Salvo: 4_curva_pareto_tradeoff.png")

# Figura 5: Comparação dos 5 Cenários Originais
cenarios_originais = {
    'Cenário Base': {'negro': 1.0, 'silica': 1.0, 'energia': 1.0},
    'Redução Moderada': {'negro': 0.8, 'silica': 1.15, 'energia': 1.0},
    'Redução Agressiva': {'negro': 0.65, 'silica': 1.25, 'energia': 1.0},
    'Substituição Borracha': {'negro': 0.7, 'silica': 1.0, 'energia': 1.0, 'bnr': 1.2},
    'Otimização Combinada': {'negro': 0.7, 'silica': 1.15, 'energia': 0.85},
    'Energia Renovável': {'negro': 0.75, 'silica': 1.18, 'energia': 0.9}
}

comparacao = []
cenario_base = X_encoded.mean().to_frame().T

for nome, mods in cenarios_originais.items():
    cenario = cenario_base.copy()
    
    if nome != 'Cenário Base':
        cenario['massa_negro_fumo_kg'] *= mods['negro']
        cenario['massa_silica_kg'] *= mods['silica']
        cenario['consumo_energetico_mj'] *= mods['energia']
    
    pred_emissao = model_emissao.predict(cenario)[0]
    pred_abrasao = model_abrasao.predict(cenario)[0]
    
    comparacao.append({
        'Cenário': nome,
        'Emissão CO2': pred_emissao,
        'Índice Abrasão': pred_abrasao
    })

comp_df = pd.DataFrame(comparacao)

# Calcular variações percentuais
base_emissao_orig = comp_df.iloc[0]['Emissão CO2']
base_abrasao_orig = comp_df.iloc[0]['Índice Abrasão']

comp_df['Δ CO2 (%)'] = ((comp_df['Emissão CO2'] - base_emissao_orig) / base_emissao_orig * 100).round(2)
comp_df['Δ Abrasão (%)'] = ((comp_df['Índice Abrasão'] - base_abrasao_orig) / base_abrasao_orig * 100).round(2)

fig5, axes = plt.subplots(1, 2, figsize=(16, 6))
fig5.suptitle('Comparação dos Cenários Propostos', fontsize=16, fontweight='bold')

# Gráfico de barras - Emissões
colors_emissao = ['gray'] + ['#27ae60' if x <= -10 else '#e67e22' 
                              for x in comp_df['Δ CO2 (%)'].iloc[1:]]
bars1 = axes[0].bar(range(len(comp_df)), comp_df['Emissão CO2'], color=colors_emissao)
axes[0].set_xticks(range(len(comp_df)))
axes[0].set_xticklabels(comp_df['Cenário'], rotation=45, ha='right')
axes[0].set_ylabel('Emissão CO2 (kg)', fontsize=11, fontweight='bold')
axes[0].set_title('Emissões Absolutas por Cenário')
axes[0].axhline(y=base_emissao_orig * 0.9, color='green', linestyle='--', 
                alpha=0.7, label='Meta -10%')
axes[0].legend()
axes[0].grid(alpha=0.3, axis='y')

# Adicionar valores nas barras
for bar, val, delta in zip(bars1, comp_df['Emissão CO2'], comp_df['Δ CO2 (%)']):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}\n({delta:+.1f}%)',
                ha='center', va='bottom', fontsize=9)

# Gráfico scatter - Trade-off
colors_scatter = ['gray'] + ['#27ae60' if (co2 <= -10 and abs(abr) <= 5) else '#e74c3c'
                              for co2, abr in zip(comp_df['Δ CO2 (%)'].iloc[1:], 
                                                  comp_df['Δ Abrasão (%)'].iloc[1:])]

axes[1].scatter(comp_df['Δ CO2 (%)'], comp_df['Δ Abrasão (%)'], 
               s=300, c=colors_scatter, alpha=0.7, edgecolors='black', linewidth=2)

for i, row in comp_df.iterrows():
    axes[1].annotate(row['Cenário'], 
                    xy=(row['Δ CO2 (%)'], row['Δ Abrasão (%)']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold')

axes[1].axvline(x=-10, color='green', linestyle='--', alpha=0.7, label='Meta CO2: -10%')
axes[1].axhline(y=5, color='red', linestyle='--', alpha=0.7, label='Limite Abrasão: +5%')
axes[1].axhline(y=-5, color='red', linestyle='--', alpha=0.7)
axes[1].set_xlabel('Variação CO2 (%)', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Variação Abrasão (%)', fontsize=11, fontweight='bold')
axes[1].set_title('Trade-off: Sustentabilidade vs Performance')
axes[1].legend()
axes[1].grid(alpha=0.3)

# Destacar região viável
axes[1].fill_between([-20, -10], -5, 5, alpha=0.2, color='green', 
                     label='Zona Viável')

plt.tight_layout()
plt.savefig('5_comparacao_cenarios.png', dpi=300, bbox_inches='tight')
print("✅ Salvo: 5_comparacao_cenarios.png")

# --- 5. RESUMO FINAL ---
print("\n" + "="*80)
print("📊 RESUMO DA VALIDAÇÃO")
print("="*80)

print(f"\n✅ QUALIDADE DOS MODELOS:")
print(f"   • Emissão CO2:  R² = {cv_r2_emissao.mean():.3f} | MAE = {cv_mae_emissao.mean():.2f} kg")
print(f"   • Abrasão:      R² = {cv_r2_abrasao.mean():.3f} | MAE = {cv_mae_abrasao.mean():.2f}")
print(f"   • RRC:          R² = {cv_r2_rrc.mean():.3f} | MAE = {cv_mae_rrc.mean():.6f}")
print(f"   • Vida Útil:    R² = {cv_r2_vida.mean():.3f} | MAE = {cv_mae_vida.mean():.0f} km")

print(f"\n✅ CENÁRIOS VIÁVEIS IDENTIFICADOS:")
print(f"   • {pareto_df['viavel'].sum()} de {len(pareto_df)} cenários simulados atendem aos critérios")
print(f"   • {len(comp_df[comp_df['Δ CO2 (%)'] <= -10])-1} dos 5 cenários propostos são viáveis")

print(f"\n✅ ARQUIVOS GERADOS:")
print(f"   1. 1_validacao_modelos.png - Performance e métricas de CV")
print(f"   2. 2_feature_importance_shap.png - Ranking de importância")
print(f"   3. 3_shap_summary_plot.png - Distribuição detalhada SHAP")
print(f"   4. 4_curva_pareto_tradeoff.png - Exploração de 200 cenários")
print(f"   5. 5_comparacao_cenarios.png - Análise dos 5 cenários principais")

print("\n" + "="*80)
print("VALIDAÇÃO COMPLETA!")
print("="*80)