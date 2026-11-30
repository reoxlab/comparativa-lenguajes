# Dónde publicar el artículo de benchmarks (Numba / Intel Python)

Fecha: 2026-11-29. Nota de investigación (nada publicado aún).
Artículo: comparativa técnica/metodológica con rigor de benchmark — Numba Intel vs conda-forge, Intel Python/MKL vs OpenBLAS, Python puro, JIT y no-GIL, en Magi y HAL, 3 ambientes. No es un resultado científico nuevo: es un estudio de rendimiento y metodología. El canónico vive en reoxlab.com.

## Recomendación principal

1. **Formal (primera opción): Computación y Sistemas (IPN).** Encaje perfecto (revista de cómputo), sin costo, indexada (JCR, Scopus, SECIHTI, SciELO), permite preprints.
2. **Preprint inmediato: arXiv** (primaria `cs.MS`, cruzadas `cs.PF` y `physics.comp-ph`) **+ Zenodo** (DOI para datos y código).
3. **Canónico web: reoxlab.com** (artículo completo en español) — todo lo demás enlaza de vuelta, nada duplica el artículo entero sin canonical.
4. **Difusión: dev.to (con canonical) + r/Python (hilo showcase mensual) + Hacker News (envío normal, texto escrito a mano por Francisco) + respuestas en Quora + LinkedIn.**
5. **Ciencia Nicolaita: viable, pero segunda opción.** Solo si pesa el ángulo institucional UMSNH. Antes de subir preprint, preguntar al editor si el preprint en arXiv choca con su requisito de "inédito".

## Veredicto: Ciencia Nicolaita

**Sí se puede, pero no es la primera opción.**

- Qué es: revista científica de la Coordinación de Investigación Científica (CIC) de la UMSNH. ISSN 2007-7068, Latindex 21693, DOI propio (10.35830). Publicación cuatrimestral (3 números/año). Órgano de difusión de la CIC-UMSNH.
- Alcance: todas las ciencias (físicas, vida, matemáticas, químicas, salud, ingenierías, arquitectura). Tipos de contribución: (a) volúmenes monográficos por convocatoria, (b) **artículos extensos con datos científicos originales que demuestren rigor en metodología, resultados y discusión**, (c) revisiones (de nicolaitas o por invitación), (d) **artículos de análisis** y debates, (e) reseñas, (f) **artículos de educación**, (g) noticias.
- Revisión: dictamen **doble ciego** con especialistas externos y/o extranjeros; decisión en máximo 2 meses; posible tercer dictamen en caso de controversia.
- Costo: **no se menciona ningún cobro en las normas editoriales** (no hay APC declarado). Acceso abierto inmediato. OJO: a diferencia de RMF y CyS, que lo declaran explícitamente, aquí no hay una frase de "sin costo" — confirmarlo por correo antes de enviar.
- Idioma: español o inglés (las normas aceptan ambos; la página "Sobre la revista" dice que los textos se redactan en español — en la práctica, español).
- Cómo se envía: plataforma OJS3/PKP **+ en paralelo la misma versión por correo** a ciencianicolaita.publicaciones@umich.mx. Siempre con **carta al editor** indicando el tipo de contribución.
- Formato: PDF, doble espacio, Times New Roman 12 pt, **máx. 25 cuartillas y 7 figuras**, título y resumen en español **y** en inglés (≤120 palabras cada resumen), máx. 5 palabras clave en ambos idiomas, datos del autor + **ORCID obligatorio**.
- Indexación: Latindex y DOI. **No está en SciELO, JCR ni Scopus** (la propia revista dice que "se propone obtener la acreditación y visibilización nacional e internacional") — visibilidad e impacto curricular limitados frente a CyS o RMF.
- Condición dura: solo materiales **originales, inéditos, exclusivamente postulados**. Un preprint en arXiv podría chocar con "inédito" — preguntar al editor antes de subirlo.

**Encaje del artículo:** regular. El benchmark cabe como artículo tipo (b) — datos originales + rigor metodológico — o como (d) artículo de análisis, o (f) educación (herramientas de cómputo para enseñar física computacional). Pero no es un resultado de física: es un estudio de herramientas. El comité puede verlo como "no es ciencia, es ingeniería de software". **Qué habría que adaptar:** enmarcarlo explícitamente como metodología con datos originales (no como nota técnica), justificar la relevancia para la física computacional (los problemas: Bratu, N-cuerpos, Ising, álgebra lineal), y recortar a 25 cuartillas / 7 figuras. El valor real de publicarlo ahí es institucional (su propia universidad, útil para su expediente de doctorado en la UMSNH), no de visibilidad.

## Tabla de venues formales (sin cobro)

| Venue | Encaje | Costo | Idioma | Revisión | Cómo enviar | Indexación |
|---|---|---|---|---|---|---|
| **Computación y Sistemas (IPN)** ⭐ primera opción | **Alto.** Revista de ciencias de la computación; un benchmark metodológico con datos originales es justo su tipo de artículo | **$0, sin APC** (declarado: "Publication has no cost for authors nor for readers") | Inglés y español | Pares, trimestral | OJS: https://cys.cic.ipn.mx/ojs/index.php/CyS (correo revista@cic.ipn.mx) | **JCR (IF 0.8, 2025-2026), Scopus, SECIHTI índice de excelencia, SciELO, DBLP, Latindex**. CC BY; permite auto-archivo (preprint, versión aceptada, publicada) |
| **Revista Mexicana de Física — sec. Enseñanza** | **Medio-alto.** La sección Enseñanza publica "formas nuevas y originales de presentar conceptos o problemas de física, experimentos o diseños... y programas originales de simulación" — un benchmark de herramientas para física computacional encaja si se enmarca como enseñanza/metodología | **$0, sin APC** (declarado: "There is no fee for article submission, processing or publication") | Español e inglés (resumen en ambos) | Arbitraje abierto (revisores conocidos), Consejo Editorial decide | OJS: https://rmf.smf.mx/ojs/ ; carta de presentación al Director indicando la sección | SciELO, e-ISSN 2683-2224, CC BY-NC-ND |
| **Revista Mexicana de Física — sec. Investigación** | Medio. Exige resultados originales en física; el benchmark solo encaja si se vende como resultado metodológico de física computacional, no como comparativa de software | $0, sin APC | Español e inglés | Arbitraje abierto | Igual que arriba | SciELO |
| **Suplemento de la Rev. Mex. de Física** | Bajo-medio. Publica volúmenes temáticos y memorias de eventos, no artículos sueltos regulares | $0, sin APC (declarado) | Español e inglés (inglés recomendado) | Pares, decisión en 4-6 semanas | OJS RMF Suplemento | — |
| **Ciencia Nicolaita (UMSNH)** | Medio. Cabe como artículo con datos originales o de análisis/educación; riesgo de que lo vean como "no-ciencia" | **Sin APC declarado** (no hay frase explícita; confirmar por correo) | Español (inglés aceptado en normas) | Doble ciego, ≤2 meses | OJS3 + copia a ciencianicolaita.publicaciones@umich.mx, con carta al editor | Latindex, DOI. No SciELO/JCR/Scopus |
| **Journal of Open Source Software (JOSS)** | Medio, **pero no para este artículo tal cual.** JOSS publica *software* de investigación, no estudios de rendimiento. El *código* del benchmark podría ser un paper JOSS aparte, si se empaqueta como software reutilizable (licencia OSI, repo público, docs, tests, ≥6 meses de historia pública). El artículo de resultados NO es un paper JOSS ("Your paper must not focus on new research results") | **$0, diamante** (sin APC, DOAJ) | Inglés | Abierta en GitHub issues, ~3 semanas | paper.md + paper.bib en el repo, envío en joss.theoj.org | ISSN 2475-9066, DOAJ, Crossref DOI |
| **Journal of Open Research Software (JORS)** | Bajo. Cobra APC; el metapaper es para describir software, no benchmarks | **£824 (metapaper) / £891 (Issues)** — descartado salvo waiver (tiene fondo de exenciones) | Inglés | Simple ciego, ~21 semanas | OJS Ubiquity Press | Scopus, DOAJ |

Descartados sin verificar a fondo (cobran APC): SoftwareX, PeerJ Computer Science, MDPI (Applied Sciences, etc.). No gastar tiempo ahí: el objetivo es $0.

## Preprints (gratis, inmediatos)

### arXiv — recomendado
- Qué es: servidor de preprints (Cornell, sin fines de lucro), sin revisión por pares, con moderación humana de alcance. +3 millones de artículos.
- Costo: $0.
- Categorías para este artículo (con precedente verificado: un paper de benchmarks HPC, Jammy et al. 2017, va exactamente así): **primaria `cs.MS` (Mathematical Software)**, cruzadas **`cs.PF` (Performance)** y **`physics.comp-ph` (Computational Physics)**. Opcional: `math.NA` (Numerical Analysis).
- Qué se necesita: cuenta en arxiv.org (mejor con correo institucional — 0004035h@umich.mx), **endorsement** para la primera entrega en una categoría (con correo institucional de una institución reconocida suele ser automático; si no, lo pide un autor establecido en el área — preguntar a un asesor o colega), manuscrito en LaTeX (arXiv compila la fuente; también acepta PDF), licencia a elegir (CC BY recomendada si luego va a revista CC BY como CyS).
- Qué aporta: visibilidad inmediata en la comunidad HPC/cómputo, citable con arXiv:YYMM.NNNNN, no bloquea el envío a revista (CyS lo permite explícitamente; RMF y CN: verificar, pero la norma general es que el preprint no cuenta como publicación previa).
- Tiempos: moderación típica 1-2 días hábiles; anuncios dom-jue 20:00 ET (corte 14:00 ET).

### Zenodo — recomendado para datos y código
- Qué es: repositorio general de CERN/OpenAIRE, gratis, archiva ≥20 años, asigna **DOI DataCite inmediato** (10.5281/zenodo.XXXXXXX).
- Para qué: subir el dataset de resultados (JSONs) y el código del benchmark como registro citable (tipo: Dataset / Software / Preprint). Hasta 50 GB y 100 archivos por registro. Integración con GitHub: cada release se archiva sola con DOI nuevo bajo un DOI conceptual.
- Qué se necesita: cuenta gratis (con ORCID, mejor), subir archivos, metadatos (título, autores, descripción, palabras clave), licencia (CC BY para el artículo/datos, MIT/Apache para el código).
- Qué aporta: DOI citable para los datos y el código (los revisores y lectores pueden reproducir), sin esperar revisión. OJO: publicar en Zenodo es permanente (no se borra; solo se versiona).

## Comunidades: plan de difusión (canónico en reoxlab.com)

Regla general: **el original vive en reoxlab.com; lo demás es resumen/enlace con canonical o con enlace de vuelta.** No duplicar el artículo entero sin canonical: Google puede rankear la copia por encima del original.

Orden de operaciones: 1) publicar en reoxlab.com; 2) verificar que Google lo indexó (Search Console); 3) preprint arXiv + Zenodo; 4) cross-post con canonical (dev.to, Hashnode, Medium); 5) compartir el enlace original con UTM en Reddit, HN, Quora, LinkedIn.

### dev.to — primera opción de cross-post
- Cómo: publicar el artículo (en inglés, o un resumen en inglés con enlace al original) con el campo `canonical_url` apuntando a reoxlab.com. También tiene importación por RSS (revisar que el canonical quede puesto; la importación a veces lo deja vacío).
- Reglas: gratis, comunidad de desarrolladores, tags (máx. 4: `python`, `numba`, `hpc`, `benchmarking`). Tiene API para publicar.
- Alcance: tráfico dev real y sostenido; no es lotería como HN/Reddit. Mejor retorno por esfuerzo para este tema.

### Hashnode — segunda opción de cross-post
- Cómo: pegar el Markdown, en los ajustes del borrador indicar que es republicación y poner la URL original (queda como canonical).
- Reglas: gratis (la API es Pro; en plan free es pegado manual).
- Alcance: feed de desarrolladores, menor que dev.to pero útil.

### Medium — con cuidado
- Cómo: herramienta "Import a story" (pone el canonical automáticamente) o pegado manual con "originally published elsewhere" + URL. **No meter el artículo en el paywall** (no entrar al Partner Program para esta historia): si queda tras el muro, nadie lo lee y el enlace pierde valor. OJO: el importador de Medium **tira los bloques de código** — para un artículo técnico, mejor pegar manual en HTML.
- Reglas: gratis publicar; audiencia general (menos técnica que dev.to). Enlaces: Medium está en la lista de **dominios vetados de r/Python** — no enlazar Medium desde Reddit.
- Alcance: bueno para público general, flojo para HPC. Úsalo solo como espejo, no como canal principal.

### Reddit
- **r/Python (1.3-1.5M):** NO se permiten posts showcase sueltos. El trabajo propio va en el **hilo showcase mensual** o en un hilo diario, como text post con flair showcase y secciones obligatorias (qué hace, público objetivo, comparación). En inglés, sin paywall, sin enlaces a Medium. Alternativa: un post de discusión con los resultados (no "miren mi proyecto", sino "esto medí y esto salió"). La cuenta debe tener historia en el sub (no solo autopromoción; regla no escrita 10:1). Los comentarios escritos por IA los borra el bot.
- **r/Numba:** nicho pequeño y ultra-específico (la librería misma). El público exacto, aunque poco tráfico. Verificar sus reglas el día de publicar (no las verifiqué a fondo).
- **r/programming (6.9M):** **sin autopromoción.** Regla 5: prohibidos los posts "I made this" y de producto. Solo se permite un *technical write-up* sobre lo técnicamente interesante, con el artículo como foco (no un enlace a GitHub ni una lista de features). **Prohibido el contenido escrito por LLM, incluso traducir o resumir con IA.** Un post que huela a marketing lo borran aunque sea bueno. Solo intentarlo con un write-up técnico escrito a mano por Francisco.
- **r/HPC:** nicho de cómputo de alto rendimiento, el público exacto para MKL/Numba. No verifiqué sus reglas a fondo: revisarlas antes de publicar.
- **r/opensource (~250k):** permite proyectos propios si son de verdad open source (repo público + licencia real). Encaja si el código del benchmark se publica en GitHub/Gitea público.
- Formato recomendado: text post en inglés con los números clave en el cuerpo + enlace al artículo en reoxlab.com y al código. Nunca solo el enlace.

### Hacker News
- **Show HN NO aplica:** es solo para cosas que la gente puede *probar* (software, demos), no para artículos de blog. Un artículo va como **envío normal** (link post).
- Reglas: título directo, sin clickbait; **el texto debe escribirlo Francisco a mano — las guías de HN prohíben texto generado por LLM, incluso para editarlo**; cuenta personal (no de marca); participar en los comentarios horas después de publicar; no pedir upvotes (penaliza al sitio, no solo al post). Los enlaces llevan `rel="nofollow"` hasta ~9-12 puntos.
- Alcance: lotería — si despega, miles de visitas en un día; si no, casi nada. Vale un intento con el envío normal.

### Quora
- Cómo: **responder preguntas** que la gente ya hace ("Is Numba faster than NumPy?", "Should I use Intel Python?", "How to speed up Python loops?"), con la respuesta completa *dentro* de Quora y el enlace al artículo solo donde ayude de verdad. No enlaces de afiliado ni comerciales. La autopromoción solo se tolera dentro de una respuesta sincera y útil.
- Spaces: se puede crear un Space ("Física computacional con Python" o similar) para coleccionar las respuestas y posts; es trabajo de comunidad a largo plazo, no tráfico inmediato.
- Alcance: lento pero constante; bueno para SEO y para preguntas que la gente busca en Google. No es el canal de lanzamiento.

### LinkedIn (extra, no pedido pero obvio)
- Su perfil se acaba de pulir. Un post con el gráfico principal + 3 números + enlace al artículo en reoxlab.com. Audiencia: colegas, reclutadores, alumnos. Cero fricción, hágalo el día del lanzamiento.

## Plan sugerido (orden)

1. **Hoy:** publicar el artículo completo en reoxlab.com (español), con el código y los datos enlazados (GitHub/Gitea público + Zenodo).
2. **Mismo día:** arXiv (cs.MS primario; cs.PF + physics.comp-ph) y Zenodo (datos + código con DOI). Verificar antes que la revista elegida acepte preprint (CyS: sí, explícito).
3. **Enviar a Computación y Sistemas** (primera opción). Si prefiere el ángulo UMSNH, Ciencia Nicolaita (preguntar antes por el preprint).
4. **Semana 1:** dev.to (canonical) + Hashnode (canonical) en inglés — resumen o traducción, no el artículo entero sin canonical. Medium solo como espejo manual sin paywall.
5. **Semana 1-2:** r/Python (hilo showcase mensual), r/Numba, r/HPC (verificar reglas), r/opensource si el código es público; HN envío normal (texto a mano); Quora: 2-3 respuestas a preguntas existentes; LinkedIn.
6. **No hacer:** duplicar el artículo entero en todos lados sin canonical; pagar APC en ningún lado; publicar en Medium y enlazarlo desde Reddit (dominio vetado); usar texto generado por IA en HN o r/programming (lo borran y mancha la cuenta); pedir upvotes.

## Fuentes consultadas (2026-11-29)

- Ciencia Nicolaita, normas editoriales y "Sobre la revista": https://cic.cn.umich.mx/cn/en/about/submissions
- Revista Mexicana de Física, normas para los autores / reglamento (sin costo declarado): https://rmf.smf.mx/ojs/ ; http://www.scielo.org.mx/revistas/rmf/einstruc.htm
- Computación y Sistemas (sin costo, indexación): https://cys.cic.ipn.mx/index.php/CyS
- JORS, submission guidelines y APC (£824/£891): https://openresearchsoftware.metajnl.com/about/submissions
- JOSS, submission requirements y política $0: https://joss.readthedocs.io/en/latest/submitting.html ; https://joss.theoj.org/about
- arXiv, categorías y endorsement: https://arxiv.org/ (precedente: arXiv:1709.09713, cs.MS + cs.PF + physics.comp-ph)
- Zenodo, guía de subida y DOI: https://zenodo.org/
- r/Python, reglas de autopromoción (hilo showcase mensual, sin Medium, sin paywall): https://www.reddit.com/r/Python/ (vía mirrors de reglas, nov 2026)
- r/programming, regla 5 (sin "I made this", sin contenido LLM): https://www.reddit.com/r/programming/
- Hacker News, Show HN guidelines (blog posts fuera; sin texto LLM): https://news.ycombinator.com/
- Medium/dev.to/Hashnode, canonical: https://dev.to/ ; https://hashnode.com/ ; https://medium.com/
- Quora, políticas de autopromoción y Spaces: https://www.quora.com/
