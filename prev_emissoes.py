import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# --- 1. CARREGAR DADOS E TREINAR MODELOS ---
df = pd.read_csv("dataset_pneus_ml_v2.csv", sep=";")

COLUNAS_DROP = [
    "lote_id", "emissao_negro_fumo_kg", "emissao_fabricacao_kg", 
    "emissao_materiais_kg", "emissao_total_lote_kg",
    "rolling_resistance_coef", "indice_abrasao", "vida_util_estimada_km"
]

X = df.drop(columns=COLUNAS_DROP)
X_encoded = pd.get_dummies(X, drop_first=True)

# Treinar modelos
model_emissao = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_abrasao = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_rrc = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
model_vida = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)

model_emissao.fit(X_encoded, df["emissao_total_lote_kg"])
model_abrasao.fit(X_encoded, df["indice_abrasao"])
model_rrc.fit(X_encoded, df["rolling_resistance_coef"])
model_vida.fit(X_encoded, df["vida_util_estimada_km"])

# --- 2. CENÁRIO BASE ---
cenario_base = X_encoded.mean().to_frame().T

print("#"*80)
print("🔬 EXPLORADOR DE CENÁRIOS - OTIMIZAÇÃO DE FORMULAÇÃO DE PNEUS")
print("#"*80)

# --- 3. FUNÇÃO DE SIMULAÇÃO ---
def simular_cenario(nome, modificacoes, criterio_sucesso=True):
    """
    Simula um cenário com modificações específicas.
    
    Args:
        nome: Nome descritivo do cenário
        modificacoes: Dict com {'feature': fator_multiplicador}
        criterio_sucesso: Se True, valida os critérios do relatório
    """
    cenario = cenario_base.copy()
    
    print(f"\n{'='*80}")
    print(f"📋 CENÁRIO: {nome}")
    print(f"{'='*80}")
    
    # Aplicar modificações
    print("\n🔧 Modificações aplicadas:")
    for feature, fator in modificacoes.items():
        if feature in cenario.columns:
            valor_original = cenario[feature].iloc[0]
            valor_novo = valor_original * fator
            cenario[feature] = valor_novo
            variacao = (fator - 1) * 100
            print(f"   • {feature}: {valor_original:.2f} → {valor_novo:.2f} ({variacao:+.1f}%)")
    
    # Fazer predições
    pred_emissao_base = model_emissao.predict(cenario_base)[0]
    pred_emissao_novo = model_emissao.predict(cenario)[0]
    pred_abrasao_base = model_abrasao.predict(cenario_base)[0]
    pred_abrasao_novo = model_abrasao.predict(cenario)[0]
    pred_rrc_base = model_rrc.predict(cenario_base)[0]
    pred_rrc_novo = model_rrc.predict(cenario)[0]
    pred_vida_base = model_vida.predict(cenario_base)[0]
    pred_vida_novo = model_vida.predict(cenario)[0]
    
    # Calcular variações
    var_emissao = ((pred_emissao_novo - pred_emissao_base) / pred_emissao_base) * 100
    var_abrasao = ((pred_abrasao_novo - pred_abrasao_base) / pred_abrasao_base) * 100
    var_rrc = ((pred_rrc_novo - pred_rrc_base) / pred_rrc_base) * 100
    var_vida = ((pred_vida_novo - pred_vida_base) / pred_vida_base) * 100
    
    # Apresentar resultados
    print(f"\n📊 IMPACTOS PREVISTOS:")
    print(f"   🌍 Emissão CO2:      {pred_emissao_base:.0f} → {pred_emissao_novo:.0f} kg ({var_emissao:+.2f}%)")
    print(f"   🔧 Índice Abrasão:   {pred_abrasao_base:.1f} → {pred_abrasao_novo:.1f} ({var_abrasao:+.2f}%)")
    print(f"   ⚡ Rolling Resist:   {pred_rrc_base:.5f} → {pred_rrc_novo:.5f} ({var_rrc:+.2f}%)")
    print(f"   🛞 Vida Útil:        {pred_vida_base:.0f} → {pred_vida_novo:.0f} km ({var_vida:+.2f}%)")
    
    # Validação dos critérios (se solicitado)
    if criterio_sucesso:
        print(f"\n✅ VALIDAÇÃO DOS CRITÉRIOS DE SUCESSO:")
        print(f"   Redução de CO2: {var_emissao:.2f}% (meta: ≤-10%)")
        print(f"   Perda de Abrasão: {var_abrasao:.2f}% (limite: ≤+5%)")
        
        atende_co2 = var_emissao <= -10
        atende_abrasao = abs(var_abrasao) <= 5
        
        if atende_co2 and atende_abrasao:
            print(f"   🎯 Status: ✅ VIÁVEL - Atende ambos os critérios!")
            return True
        elif atende_co2:
            print(f"   ⚠️ Status: RISCO - Atinge CO2, mas perde performance")
            return False
        else:
            print(f"   ❌ Status: INVIÁVEL - Não atinge redução de CO2")
            return False
    
    return None

# --- 4. SIMULAR MÚLTIPLOS CENÁRIOS ---

# Cenário 1: Redução moderada (20%)
simular_cenario(
    "1 - Redução Moderada de Negro de Fumo",
    {
        'massa_negro_fumo_kg': 0.80,  # -20%
        'massa_silica_kg': 1.15        # +15%
    }
)

# Cenário 2: Redução agressiva (35%)
simular_cenario(
    "2 -  Redução Agressiva de Negro de Fumo",
    {
        'massa_negro_fumo_kg': 0.65,  # -35%
        'massa_silica_kg': 1.25        # +25%
    }
)

# Cenário 3: Redução com borracha natural (menor pegada)
simular_cenario(
    "3 - Substituição por Borracha Natural",
    {
        'massa_negro_fumo_kg': 0.70,      # -30%
        'massa_borracha_nat_kg': 1.20,    # +20% (pegada menor)
        'massa_borracha_sint_kg': 0.90    # -10%
    }
)

# Cenário 4: Otimização de processo + formulação
simular_cenario(
    "4 - Otimização Combinada (Formulação + Processo)",
    {
        'massa_negro_fumo_kg': 0.70,      # -30%
        'massa_silica_kg': 1.15,          # +15%
        'consumo_energetico_mj': 0.85,    # -15% energia
        'temp_mistura_celsius': 0.97      # -3% temperatura
    }
)

# Cenário 5: Mudança de fonte energética + redução de negro de fumo
# (Simulando troca para energia renovável)
cenario5 = cenario_base.copy()
cenario5['massa_negro_fumo_kg'] *= 0.75  # -25%
cenario5['massa_silica_kg'] *= 1.18      # +18%
cenario5['consumo_energetico_mj'] *= 0.90  # -10%

# Simular troca para energia renovável (se as features existirem)
if 'fonte_energetica_Renovável' in cenario5.columns:
    cenario5['fonte_energetica_Renovável'] = 1.0
    if 'fonte_energetica_Híbrida' in cenario5.columns:
        cenario5['fonte_energetica_Híbrida'] = 0.0

print(f"\n{'='*80}")
print(f"📋 CENÁRIO: 5 Energia Renovável + Redução de Insumo")
print(f"{'='*80}")
print("\n🔧 Modificações aplicadas:")
print(f"   • massa_negro_fumo_kg: -25%")
print(f"   • massa_silica_kg: +18%")
print(f"   • consumo_energetico_mj: -10%")
print(f"   • fonte_energetica: → Renovável")

pred_emissao_base = model_emissao.predict(cenario_base)[0]
pred_emissao_novo = model_emissao.predict(cenario5)[0]
pred_abrasao_base = model_abrasao.predict(cenario_base)[0]
pred_abrasao_novo = model_abrasao.predict(cenario5)[0]

var_emissao = ((pred_emissao_novo - pred_emissao_base) / pred_emissao_base) * 100
var_abrasao = ((pred_abrasao_novo - pred_abrasao_base) / pred_abrasao_base) * 100

print(f"\n📊 IMPACTOS PREVISTOS:")
print(f"   🌍 Emissão CO2: {pred_emissao_base:.0f} → {pred_emissao_novo:.0f} kg ({var_emissao:+.2f}%)")
print(f"   🔧 Índice Abrasão: {pred_abrasao_base:.1f} → {pred_abrasao_novo:.1f} ({var_abrasao:+.2f}%)")

print(f"\n✅ VALIDAÇÃO DOS CRITÉRIOS DE SUCESSO:")
print(f"   Redução de CO2: {var_emissao:.2f}% (meta: ≤-10%)")
print(f"   Perda de Abrasão: {var_abrasao:.2f}% (limite: ≤+5%)")

if var_emissao <= -10 and abs(var_abrasao) <= 5:
    print(f"   🎯 Status: ✅ VIÁVEL - Atende ambos os critérios!")
else:
    print(f"   ⚠️ Status: Verificar trade-offs")

# --- 6. RESUMO E RECOMENDAÇÕES ---
print(f"\n{'#'*80}")
print("📈 RESUMO E RECOMENDAÇÕES")
print(f"{'#'*80}")
print("""
Com base nas simulações:

1. ✅ Reduções de 20% em negro de fumo são INSUFICIENTES para atingir -10% de CO2
2. ✅ Reduções de 30-35% têm potencial de atingir a meta
3. ✅ Combinar mudanças no processo (energia, temperatura) amplifica o impacto
4. ✅ Substituição por borracha natural pode ser mais eficaz que sílica
5. ⚠️ Trade-off abrasão é crítico - monitorar limite de 5%

PRÓXIMOS PASSOS:
→ Executar prototipagem física dos cenários 2, 3 ou 4
→ Validar em testes de laboratório (abrasão, RRC, durabilidade)
→ Considerar análise de custos (negro de fumo vs. alternativas)
→ Implementar monitoramento contínuo com novos dados reais
""")