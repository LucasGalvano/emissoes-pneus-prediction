import numpy as np
import pandas as pd

np.random.seed(42)
n = 100

# ========================================
# 1. VARIÁVEIS INDEPENDENTES (BASE)
# ========================================

tipo_pneu = np.random.choice(["Passeio", "Caminhão", "SUV"], n, p=[0.5, 0.3, 0.2])
fonte_energia = np.random.choice(["Fóssil", "Renovável", "Híbrida"], n, p=[0.6, 0.2, 0.2])

# Massa do lote (kg) - varia por tipo de pneu
massa_lote_base = {"Passeio": 800, "Caminhão": 1500, "SUV": 1100}
massa_lote = np.array([massa_lote_base[t] + np.random.normal(0, 150) for t in tipo_pneu])
massa_lote = np.clip(massa_lote, 500, 2000).astype(int)

# ========================================
# 2. COMPOSIÇÃO QUÍMICA (FEATURES)
# ========================================

# Negro de fumo (%) - maior variação
perc_negro_fumo = np.clip(np.random.normal(25, 8, n), 10, 45)

# Sílica (material alternativo) - FORTE correlação inversa com negro de fumo
perc_silica = np.clip(40 - 0.85 * perc_negro_fumo + np.random.normal(0, 3, n), 5, 35)

# Borracha natural (%)
perc_borracha_natural = np.clip(np.random.normal(30, 6, n), 20, 45)

# Borracha sintética (%) - complemento
perc_borracha_sintetica = np.clip(100 - perc_negro_fumo - perc_silica - perc_borracha_natural + 
                                   np.random.normal(0, 2, n), 10, 40)

# MASSAS ABSOLUTAS (kg) - FEATURES CRÍTICAS PARA O MODELO
massa_negro_fumo_kg = (massa_lote * perc_negro_fumo / 100)
massa_silica_kg = (massa_lote * perc_silica / 100)
massa_borracha_nat_kg = (massa_lote * perc_borracha_natural / 100)
massa_borracha_sint_kg = (massa_lote * perc_borracha_sintetica / 100)

# ========================================
# 3. PARÂMETROS DE PROCESSO
# ========================================

# Tempo de mistura (min) - depende da massa E da composição
tempo_mistura = 15 + (massa_lote - 1000) * 0.008 + \
                (perc_negro_fumo - 25) * 0.15 + \
                np.random.normal(0, 2, n)
tempo_mistura = np.clip(tempo_mistura, 10, 25)

# Temperatura de mistura (°C)
temp_mistura = np.clip(np.random.normal(160, 10, n), 140, 180)

# Consumo energético (MJ) - depende de TUDO
consumo_base = {"Passeio": 100, "Caminhão": 120, "SUV": 110}
consumo_energetico = np.array([consumo_base[t] for t in tipo_pneu]) + \
                     (massa_lote / 1000) * 30 + \
                     tempo_mistura * 2 + \
                     (temp_mistura - 160) * 0.3 + \
                     np.random.normal(0, 10, n)
consumo_energetico = np.clip(consumo_energetico, 90, 200)

# ========================================
# 4. EMISSÕES POR LOTE (TARGETS) - CORRIGIDO
# ========================================

# EMISSÃO DO NEGRO DE FUMO (~70% do total)
# Fator: 2.5 kg CO2eq por kg de negro de fumo
# Ruído: 12-15% do valor base (mais realista)
emissao_negro_fumo_base = massa_negro_fumo_kg * 2.5
emissao_negro_fumo_lote = emissao_negro_fumo_base * (1 + np.random.normal(0, 0.12, n))
emissao_negro_fumo_lote = np.clip(emissao_negro_fumo_lote, 30, 2500)

# EMISSÃO DA FABRICAÇÃO (processo) - ~8% do total
fator_energia = np.where(fonte_energia == "Renovável", 0.020, 
                         np.where(fonte_energia == "Híbrida", 0.035, 0.055))
emissao_fabricacao_base = consumo_energetico * fator_energia
emissao_fabricacao_lote = emissao_fabricacao_base * (1 + np.random.normal(0, 0.15, n))
emissao_fabricacao_lote = np.clip(emissao_fabricacao_lote, 2, 20)

# EMISSÃO DE MATERIAIS ALTERNATIVOS - ~22% do total
# Sílica: 0.8 kg CO2/kg, Borracha sint: 2.2 kg CO2/kg, Borracha nat: 0.5 kg CO2/kg
emissao_materiais = (massa_silica_kg * 0.8 + 
                     massa_borracha_sint_kg * 2.2 + 
                     massa_borracha_nat_kg * 0.5) * \
                    (1 + np.random.normal(0, 0.10, n))
emissao_materiais = np.clip(emissao_materiais, 50, 600)

# EMISSÃO TOTAL DO LOTE (kg CO2eq)
emissao_total_lote = emissao_negro_fumo_lote + emissao_fabricacao_lote + emissao_materiais

# ========================================
# 5. PROPRIEDADES TÉCNICAS (TARGETS)
# ========================================

# Rolling Resistance Coefficient
# Relação não-linear com negro de fumo e sílica
rrc_base = 0.0095 + (perc_negro_fumo - 25) * 0.00018 - \
           (perc_silica - 20) * 0.00012 + \
           (temp_mistura - 160) * 0.000015
rrc = rrc_base * (1 + np.random.normal(0, 0.08, n))
rrc = np.clip(rrc, 0.0070, 0.0135)

# Índice de Abrasão
# FORTE dependência do negro de fumo (mais negro = mais durável)
indice_base = 115 - (perc_negro_fumo - 25) * 1.5 + \
              (perc_silica - 20) * 0.6 + \
              (temp_mistura - 160) * 0.15
indice_abrasao = indice_base * (1 + np.random.normal(0, 0.05, n))
indice_abrasao = np.clip(indice_abrasao, 85, 145).astype(int)

# Durabilidade estimada (km)
vida_util_base = 55000 - (indice_abrasao - 115) * 280
vida_util_estimada = vida_util_base * (1 + np.random.normal(0, 0.08, n))
vida_util_estimada = np.clip(vida_util_estimada, 30000, 75000).astype(int)

# ========================================
# 6. CRIAR DATAFRAME
# ========================================

df = pd.DataFrame({
    # Identificação
    "lote_id": [f"L{i+1:03d}" for i in range(n)],
    "tipo_pneu": tipo_pneu,
    
    # Features de Composição (PERCENTUAIS)
    "perc_negro_fumo": perc_negro_fumo.round(1),
    "perc_silica": perc_silica.round(1),
    "perc_borracha_natural": perc_borracha_natural.round(1),
    "perc_borracha_sintetica": perc_borracha_sintetica.round(1),
    
    # Features de Processo
    "massa_lote_kg": massa_lote,
    "tempo_mistura_min": tempo_mistura.round(1),
    "temp_mistura_celsius": temp_mistura.round(0).astype(int),
    "fonte_energetica": fonte_energia,
    "consumo_energetico_mj": consumo_energetico.round(1),
    
    # FEATURES CRÍTICAS: Massas Absolutas (kg)
    "massa_negro_fumo_kg": massa_negro_fumo_kg.round(2),
    "massa_silica_kg": massa_silica_kg.round(2),
    "massa_borracha_nat_kg": massa_borracha_nat_kg.round(2),
    "massa_borracha_sint_kg": massa_borracha_sint_kg.round(2),
    
    # Targets - Emissões (detalhadas)
    "emissao_negro_fumo_kg": emissao_negro_fumo_lote.round(2),
    "emissao_fabricacao_kg": emissao_fabricacao_lote.round(2),
    "emissao_materiais_kg": emissao_materiais.round(2),
    "emissao_total_lote_kg": emissao_total_lote.round(2),
    
    # Targets - Propriedades Técnicas
    "rolling_resistance_coef": rrc.round(5),
    "indice_abrasao": indice_abrasao,
    "vida_util_estimada_km": vida_util_estimada
})

# ========================================
# 7. SALVAR DATASET
# ========================================

df.to_csv("dataset_pneus_ml_v2.csv", sep=";", index=False)
print("✅ Dataset CORRIGIDO salvo como 'dataset_pneus_ml_v2.csv'")
print(f"\n📊 Shape: {df.shape}")

# ========================================
# 8. VALIDAÇÃO DE QUALIDADE
# ========================================

print("\n" + "="*60)
print("📈 VALIDAÇÃO DE CORRELAÇÕES")
print("="*60)

corr_abs_negro_emissao = df["massa_negro_fumo_kg"].corr(df["emissao_total_lote_kg"])
corr_perc_negro_emissao = df["perc_negro_fumo"].corr(df["emissao_total_lote_kg"])
corr_negro_abrasao = df["perc_negro_fumo"].corr(df["indice_abrasao"])
corr_massa_lote_emissao = df["massa_lote_kg"].corr(df["emissao_total_lote_kg"])

print(f"✓ Massa Absoluta Negro de Fumo x Emissão Total: {corr_abs_negro_emissao:.3f} (esperado: > 0.85)")
print(f"✓ % Negro de Fumo x Emissão Total: {corr_perc_negro_emissao:.3f}")
print(f"✓ Massa Lote x Emissão Total: {corr_massa_lote_emissao:.3f} (esperado: > 0.75)")
print(f"✓ % Negro de Fumo x Índice Abrasão: {corr_negro_abrasao:.3f} (esperado: < -0.6)")

print("\n📊 Primeiras 5 linhas:")
print(df.head())

# Análise detalhada
print("\n" + "="*60)
print("🔍 ANÁLISE DE EMISSÕES POR COMPONENTE (média)")
print("="*60)
print(f"Emissão Negro de Fumo: {df['emissao_negro_fumo_kg'].mean():.2f} kg CO2eq (~{df['emissao_negro_fumo_kg'].mean()/df['emissao_total_lote_kg'].mean()*100:.1f}%)")
print(f"Emissão Fabricação: {df['emissao_fabricacao_kg'].mean():.2f} kg CO2eq (~{df['emissao_fabricacao_kg'].mean()/df['emissao_total_lote_kg'].mean()*100:.1f}%)")
print(f"Emissão Materiais: {df['emissao_materiais_kg'].mean():.2f} kg CO2eq (~{df['emissao_materiais_kg'].mean()/df['emissao_total_lote_kg'].mean()*100:.1f}%)")
print(f"Emissão TOTAL: {df['emissao_total_lote_kg'].mean():.2f} kg CO2eq")

if corr_abs_negro_emissao > 0.85 and corr_negro_abrasao < -0.6:
    print("\n🎯 Dataset APROVADO para ML!")
else:
    print("\n⚠️ Dataset ainda precisa de ajustes")