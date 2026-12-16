from __future__ import annotations

import re
from collections.abc import Iterable

from .profiles import detect_document_profile
from .schemas import SPAN_FIELDS, Annotation, TextSpan
from .segmenter import weak_clause_type


_MODAL_RE = re.compile(
    r"\b(?:must\s+never|must\s+not|shall\s+not|may\s+not|must|shall|may|"
    r"is\s+required\s+to|are\s+required\s+to|is\s+responsible\s+for|"
    r"are\s+responsible\s+for|is\s+to|are\s+to|can|"
    r"no\s+podr[aá]n?|no\s+(?:deber[aá]n?|debe(?:n)?)|se\s+deber[aá]n?|"
    r"deber[aá]n?|(?:se\s+)?debe(?:n)?|tendr[aá]n?|podr[aá]n?|"
    r"(?:se\s+)?puede(?:n)?|se\s+podr[aá])\b",
    re.IGNORECASE,
)
_LEADING_CONDITION_RE = re.compile(
    r"^\s*(?P<condition>(?:if|when|whenever|where|unless|before|after|until|upon|in case of|for|"
    r"when acting as|cuando|siempre que|si|salvo que|antes de|despu[eé]s de|hasta|al|"
    r"en caso de|para|como parte de)\b.*?)"
    r"(?:,|:)\s*(?:then\s+|entonces\s+)?",
    re.IGNORECASE,
)
_LEADING_COLON_CONDITION_RE = re.compile(
    r"^\s*(?P<condition>(?:if|when|whenever|where|unless|before|after|until|upon|in case of|for|"
    r"when acting as|cuando|siempre que|si|salvo que|antes de|despu[eé]s de|hasta|al|"
    r"en caso de|para|como parte de)\b[^:]{1,300})"
    r":\s*",
    re.IGNORECASE,
)
_CONDITION_MARK_RE = re.compile(
    r"\b(?:when|whenever|where|only\s+if|if|unless|before|after|until|upon|in case of|provided that|"
    r"to\s+ensure\s+that|"
    r"depending on|based on|"
    r"cuando|siempre que|si|salvo que|antes de|despu[eé]s de|hasta|en caso de|"
    r"siempre y cuando|en funci[oó]n de|seg[uú]n|ante|s[oó]lo para|"
    r"[uú]nicamente para)\b",
    re.IGNORECASE,
)
_NUMBER_WORD = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)"
)
_TIME_UNIT = (
    r"(?:hours?|days?|weeks?|months?|years?|horas?|d[ií]as?|semanas?|mes(?:es)?|años?)"
)
_FREQUENCY_RE = re.compile(
    rf"\b(?:continuous(?:ly)?(?:\s*\(24/7\)\s+basis)?|at\s+all\s+times|regularly|"
    rf"immediately|upon\s+hire|"
    rf"on\s+(?:an\s+)?(?:ongoing|regular)\s+basis|"
    rf"daily|weekly|monthly|quarterly|annual(?:ly)?|periodically|at\s+least\s+annually|"
    rf"at\s+least\s+(?:once\s+)?every\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"no\s+less\s+frequently\s+than\s+once\s+every\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"once\s+every\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"every\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|within\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"continuamente|(?<!mejora\s)continu[oa]|regularmente|de\s+(?:manera|forma)\s+(?:continua|regular)|"
    rf"en\s+forma\s+inmediata|inmediatamente|de\s+manera\s+permanente|"
    rf"permanente\s+y\s+continu[oa]|diariamente|semanalmente|mensualmente|trimestralmente|"
    rf"semestralmente|anualmente|anual|peri[oó]dicamente|peri[oó]dic[oa]s?|"
    rf"con\s+una\s+antelaci[oó]n\s+(?:m[ií]nima\s+)?de\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"con\s+una\s+antelaci[oó]n\s+no\s+menor\s+al\s+tiempo\s+operativo\s+necesario|"
    rf"(?:en\s+)?(?:un\s+)?tiempo\s+no\s+mayor\s+a\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"no\s+mayor\s+al\s+plazo\s+[^,.;:]+|"
    rf"con\s+una\s+periodicidad\s+(?:m[ií]nima\s+)?(?:diaria|semanal|mensual|trimestral|semestral|anual)|"
    rf"(?:actualizaci[oó]n\s+)?peri[oó]dica\s+(?:m[ií]nima\s+)?(?:diaria|semanal|mensual|trimestral|semestral|anual)|"
    rf"como\s+m[ií]nimo\s+cada\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"al\s+menos\s+una\s+vez\s+cada\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|"
    rf"cada\s+{_NUMBER_WORD}\s+{_TIME_UNIT}|dentro\s+de\s+{_NUMBER_WORD}\s+{_TIME_UNIT})\b",
    re.IGNORECASE,
)

_VERIFICATION_METHOD_RE = re.compile(
    r"\b(?:examine|interview|observe|inspect|obtain|determine|conduct|check|compare|review|test|sample|"
    r"verify|confirm|"
    r"examinar|entrevistar|observar|inspeccionar|obtener|determinar|realizar|comprobar|comparar|"
    r"revisar|probar|muestrear|verificar|confirmar)\b",
    re.IGNORECASE,
)
_NON_DOCUMENTARY_METHODS = {
    "interview",
    "observe",
    "entrevistar",
    "observar",
}

_EVIDENCE_HEADS = (
    r"evidence|records?|logs?|audit trails?|documentation|documents?|policies|procedures|"
    r"reports?|minutes|configuration standards?|configuration settings?|configurations?|"
    r"inventor(?:y|ies)|information|lists?|approvals?|tickets?|screenshots?|test results?|"
    r"evidencias?|registros?|documentaci[oó]n|documentos?|pol[ií]ticas|procedimientos?|"
    r"informes?|actas|est[aá]ndares de configuraci[oó]n|configuraciones?|inventarios?|"
    r"informaci[oó]n|listas?|aprobaciones?|capturas de pantalla|resultados? de pruebas?"
)
_EVIDENCE_PHRASE_RE = re.compile(
    rf"\b(?:(?:the|a|an|all|any|relevant|applicable|documented|approved|current|formal|"
    rf"network|security|change|control|device|system|la|las|los|el|toda|todo|pertinente|"
    rf"aplicable|documentad[oa]s?|aprobad[oa]s?|vigente|formal)\s+){{0,5}}"
    rf"(?:{_EVIDENCE_HEADS})\b"
    rf"(?:\s+(?:of|for|from|with|de|del|para|con)\s+(?:[\wÀ-ÿ'’/-]+\s*){{1,8}})?",
    re.IGNORECASE,
)

_REQUIREMENT_EVIDENCE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for pattern in (
        r"\bLos\s+informes?\s+de\s+las\s+evaluaciones.*?(?=\s+ser[aá]n\s+considerad[oa]s?\b)",
        r"\bun\s+registro\s+detallado\s+de\s+.+?(?=\.$|$)",
        r"\blas\s+evidencias\b",
        r"\bAn?\s+inventory\s+of\s+.+?(?=,\s+is\s+maintained\b)",
        r"\bAll\s+security\s+policies\s+and\s+operational\s+procedures.+?(?=\s+are\s*:\s*Documented\b)",
        r"\bbusiness\s+justification\b(?=\s+is\s+documented\b)",
        r"\badditional\s+security\s+features\b(?=\s+are\s+documented\b)",
        r"\bWritten\s+procedures\b(?=\s+must\s+exist\b)",
    )
)

_CONTROL_HEADS = (
    r"change[- ]detection mechanisms?|change control (?:processes?|procedures?)|"
    r"file integrity monitoring|incident response(?: procedures?)?|security awareness training|"
    r"vulnerability scanning process|endpoint protection platform|endpoint detection and response|"
    r"RMA controls?|security controls?|access controls?|audit logs?|logging|"
    r"firewalls?|secure zones?|segmentation(?: strategy)?|multi-factor authentication|MFA|2FA|"
    r"anti-malware(?: software)?|authentication mechanisms?|strong cryptography|encryption|"
    r"hardware security modules?|HSMs?|dual control|split knowledge|security protocols?|backups?|"
    r"c[oó]digos de seguridad renovables|esquemas? de control y monitoreo continuo|"
    r"controles? sobre los valores ingresados|cortafuegos|zonas? seguras?|"
    r"segmentaci[oó]n|segregaci[oó]n f[ií]sica y l[oó]gica|autenticaci[oó]n multifactor|"
    r"mecanismos? de autenticaci[oó]n din[aá]mica|m[eé]todos? de autenticaci[oó]n|"
    r"cifrado|control de accesos?|"
    r"algoritmos? de hash|control dual|conocimiento dividido|copias? de respaldo|"
    r"borrado seguro|repositorios? para el registro del ciberincidente"
)
_CONTROL_PHRASE_RE = re.compile(
    rf"\b(?:(?:the|a|an|all|formal|documented|secure|network|security|change|configuration|"
    rf"risk|access|internal|continuous|regular|el|la|los|las|un|una|formal|documentad[oa]s?|"
    rf"segur[oa]s?|red|seguridad|cambio|configuraci[oó]n|riesgo|acceso|interno|continuo)\s+){{0,4}}"
    rf"(?:{_CONTROL_HEADS})\b"
    rf"(?:\s*\((?:EPP|EDR|HSMs?)\))?"
    rf"(?:\s+(?:of|for|from|with|de|del|para|con|sobre)\s+(?:[\wÀ-ÿ'’/-]+\s*){{1,10}})?",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?:[-'’][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)*")
_REFERENCE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
    r"(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s*:?\s*",
    re.IGNORECASE,
)
_ACTION_WORDS = (
    "implement|maintain|define|establish|ensure|document|review|use|restrict|remove|"
    "monitor|protect|perform|retain|apply|design|approve|supervise|assess|include|align|"
    "adopt|identify|verify|configure|log|test|assign|train|develop|manage|classify|notify|"
    "process|render|keep|store|transmit|encrypt|prevent|detect|address|support|authenticate|"
    "authorize|track|inventory|safeguard|coordinate|report|demonstrate|promote|accept|"
    "have|provide|capture|revoke|allow|require|communicate|correlate|delete|limit|consider|look|"
    "match|comply|occur|exist|follow|meet|exceed|appear|divulge|enter|show|display|indicate|"
    "replace|disable|output|predict|determine|generate|translate|mask|create|inject|decrypt|"
    "record|confirm|convey|necessitate|inspect|examine|secure|sign|date|reload|screen|power|ship|"
    "handle|administer|enforce|conduct|cover|incorporate|validate|act|submit|place|compare|"
    "archive|recover|block|contain|acknowledge|receive|result|oblige|"
    "shred|incinerate|pulp|reconstruct|"
    "implementar|mantener|definir|establecer|asegurar|documentar|revisar|utilizar|"
    "restringir|remover|monitorear|proteger|realizar|conservar|aplicar|diseñar|aprobar|"
    "supervisar|evaluar|garantizar|disponer|contar|incluir|alinearse|adoptar|identificar|"
    "verificar|configurar|registrar|probar|asignar|capacitar|desarrollar|gestionar|"
    "clasificar|notificar|procesar|cifrar|prevenir|detectar|coordinar|informar|demostrar|"
    "promover|aceptar|delinear|formar|poseer|contemplar|limitar|comunicar|correlacionar|borrar|considerar|"
    "coincidir|cumplir|ocurrir|existir|seguir|mostrar|reemplazar|deshabilitar|predecir|determinar|"
    "generar|traducir|enmascarar|crear|inyectar|descifrar|administrar|controlar|obligar|"
    "proveer|ofrecer|ejecutar|permitir|ser|estar|tener|encontrar|efectuar|proceder|"
    "descartar|reasignar|vigilar|habilitar|alcanzar|requerir|responder|recuperar|"
    "encuadrar|recomendar|bloquear|comprometer|poner|recibir"
)
_IMPERATIVE_ACTION_RE = re.compile(
    rf"^\s*(?:(?:Requirement\s+\d+(?:\.\d+)*|(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s*)?"
    rf"(?:(?:Control Objective|Control Statement)\s*:\s*)?"
    rf"(?P<action>control\s*/\s*protect|(?:{_ACTION_WORDS})(?:se)?)\b",
    re.IGNORECASE,
)
_LEADING_GERUND_ACTION_RE = re.compile(
    r"^\s*(?:(?:Requirement\s+\d+(?:\.\d+)*|(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s*)?"
    r"(?P<action>Reviewing|Installing|Maintaining|Generating|Configuring|Inspecting|Testing|"
    r"Retaining|Confirming|Documenting|Examining|Securing|Monitoring|Recording|Verifying|"
    r"Implementing|Identifying|Covering)\b"
    r"(?!\s+(?:must|shall|may|can|should|will|is|are|was|were|"
    r"debe(?:n)?|deber[aá]n?|podr[aá]n?|es|son|est[aá]n)\b)",
    re.IGNORECASE,
)
_LEADING_PARTICIPLE_ACTION_RE = re.compile(
    r"^\s*(?:(?:Requirement\s+\d+(?:\.\d+)*|(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s*)?"
    r"(?P<action>Defined|Identified|Implemented|Documented|Assigned|Maintained|Reviewed|"
    r"Approved|Established|Protected|Restricted|Performed|Retained|Configured|Monitored|"
    r"Deployed|Installed|Enabled|Disabled|Secured|Managed|Changed|Removed|Used|Stored|"
    r"Transmitted|Encrypted|Detected|Prevented|Addressed|Supported|Authenticated|Authorized|"
    r"Logged|Tracked|Tested|Trained|Applied|Processed|Created|Displayed|Deleted|Masked|"
    r"Generated|Limited|Confirmed|Updated|Published|Disseminated|Destroyed|Modified|Evolved|"
    r"Safeguarded|Allowed|Permitted|Submitted|Placed|Compared|Archived|Recovered|Incorporated)\b",
    re.IGNORECASE,
)
_COLON_INFINITIVE_ACTION_RE = re.compile(
    r":\s*(?P<action>[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?:ar|er|ir)"
    r"(?:\s+(?:y|e)\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?:ar|er|ir))?)\b",
    re.IGNORECASE,
)
_COLON_DETAIL_ACTION_RE = re.compile(
    r":\s*(?P<action>Reviewing|Installing|Generating|Configuring|Including|Maintaining|"
    r"Recording|Monitoring|Testing|Inspecting|Documenting|Applying|Using|Installed|Configured|"
    r"Documented|Enabled|Disabled|Actively\s+running)\b",
    re.IGNORECASE,
)
_COLON_PASSIVE_ACTION_RE = re.compile(
    r"\b(?:is|are|son|est[aá]n)\s*:\s*"
    r"(?P<action>(?:[A-Za-zÁÉÍÓÚÜÑáéíóúüñ-]+(?:ed|en)|kept|known|set|in\s+use)"
    r"(?:\s+(?:and|or|y|e|o)\s+(?:[A-Za-zÁÉÍÓÚÜÑáéíóúüñ-]+(?:ed|en)|"
    r"kept|known|set|in\s+use))?)\b",
    re.IGNORECASE,
)
_PASSIVE_ACTION_RE = re.compile(
    r"\b(?:is|are|was|were|be|son|est[aá]n|ser[aá]n?|se encuentran)\s*:?[ ]*"
    r"(?:(?:not|never|only|immediately|physically|regularly|appropriately\s+and\s+periodically|"
    r"appropriately|periodically|promptly|securely|formally|specifically|"
    r"strictly|cross-cut|no|nunca|solamente|inmediatamente|f[ií]sicamente|peri[oó]dicamente)\s+){0,4}"
    r"(?P<action>(?:defined|identified|implemented|documented|assigned|understood|maintained|reviewed|"
    r"approved|established|protected|restricted|performed|retained|configured|monitored|"
    r"deployed|installed|enabled|disabled|secured|managed|changed|removed|used|stored|"
    r"transmitted|encrypted|rendered|detected|prevented|addressed|supported|authenticated|"
    r"authorized|logged|tracked|inventoried|tested|trained|kept|known|applied|processed|"
    r"created|displayed|shown|followed|deleted|masked|generated|translated|matched|met|"
    r"limited|confirmed|updated|separated|enforced|revoked|surrendered|deactivated|secured|"
    r"classified|conducted|backed\s+up|screened|trained|conveyed|prohibited|powered|notified|"
    r"inspected|signed|dated|reloaded|shipped|submitted|placed|compared|archived|recovered|incorporated|"
    r"set|developed|verified|allowed|synchronized|designated|"
    r"ranked|corrected|re-evaluated|evaluated|handled|administered|controlled|destroyed|"
    r"modified|evolved|safeguarded|published|disseminated|permitted|provided|scanned|considered|"
    r"shredded|incinerated|pulped|"
    r"alcanzados?|alcanzadas?|"
    r"definidos?|implementados?|documentados?|asignados?|comprendidos?|mantenidos?|"
    r"revisados?|aprobados?|establecidos?|protegidos?|restringidos?|configurados?|considerad[oa]s?|"
    r"monitoreados?|procesados?|cifrados?|conservados?|utilizados?|permitidos?|permitidas?)(?:\s+(?:up\s+to\s+date|"
    r"to\s+all\s+affected\s+parties))?"
    r"(?:(?:\s*,\s*|\s+(?:and|or|y|e|o|u)\s+|\s*,\s*(?:and|or|y|e|o|u)\s+)"
    r"(?:(?:formally|specifically|securely|promptly|immediately)\s+)?"
    r"(?:defined|identified|implemented|documented|assigned|understood|maintained|reviewed|approved|"
    r"established|protected|restricted|performed|retained|configured|monitored|deployed|"
    r"installed|enabled|disabled|secured|managed|changed|removed|used|stored|transmitted|"
    r"encrypted|rendered|detected|prevented|addressed|supported|authenticated|authorized|"
    r"logged|tracked|inventoried|tested|trained|kept|known|applied|processed|"
    r"created|displayed|shown|followed|deleted|masked|generated|translated|matched|met|"
    r"limited|confirmed|updated|separated|enforced|revoked|surrendered|deactivated|secured|"
    r"classified|conducted|backed\s+up|screened|trained|conveyed|prohibited|powered|notified|"
    r"inspected|signed|dated|reloaded|shipped|submitted|placed|compared|archived|recovered|incorporated|"
    r"set|developed|verified|allowed|synchronized|designated|"
    r"ranked|corrected|re-evaluated|evaluated|handled|administered|controlled|destroyed|"
    r"modified|evolved|safeguarded|published|disseminated|permitted|provided|scanned|considered|"
    r"shredded|incinerated|pulped|"
    r"alcanzados?|alcanzadas?|"
    r"definidos?|implementados?|documentados?|asignados?|comprendidos?|mantenidos?|"
    r"revisados?|aprobados?|establecidos?|protegidos?|restringidos?|configurados?|considerad[oa]s?|"
    r"monitoreados?|procesados?|cifrados?|conservados?|utilizados?|permitidos?|permitidas?)){0,5})",
    re.IGNORECASE,
)
_ACTIVE_ACTION_RE = re.compile(
    r"\b(?P<action>safeguards?|protects?|maintains?|implements?|defines?|establishes?|"
    r"ensures?|documents?|reviews?|restricts?|monitors?|retains?|applies|approves?|"
    r"assesses|identifies|configures?|manages?|processes|stores?|transmits?|prevents?|"
    r"detects?|supports?|tracks?|includes?|coordinates?|reports?|uses?|captures?|records?|looks?|"
    r"confirms?|provides?|allows?|necessitates?|conveys?|requires?|receives?|results?|covers?|exceeds?|"
    r"incorporates?|validates?|acts?|submits?|places?|compares?|archives?|recovers?|"
    r"performs?|removes?|blocks?|contains?|acknowledges?|has|have|"
    r"enforces?|administers?|handles?|conducts?|"
    r"protege|mantiene|implementa|define|establece|asegura|documenta|revisa|restringe|"
    r"monitorea|conserva|aplica|aprueba|eval[uú]a|identifica|configura|gestiona|procesa|"
    r"almacena|transmite|previene|detecta|incluye|coordina|informa|provee|ofrece|"
    r"ejecuta|realiza|garantiza|permite|administra|controla|obliga(?:n)?)\b",
    re.IGNORECASE,
)
_SUBJECT_ANCHOR_RE = re.compile(
    r"\b(?:las entidades|la entidad|los sujetos obligados|el sujeto obligado|"
    r"el directorio|la gerencia|la alta gerencia|los responsables|the entities|the entity|"
    r"the organization|the assessor|the customer|the user|organizations?|entities|users?)\b",
    re.IGNORECASE,
)
_COORDINATED_ACTION_RE = re.compile(
    rf"\b(?:and|or|y|e|o|u)\s+(?P<action>(?:{_ACTION_WORDS})(?:ing|ed|d|es|s|ado|ada|ados|adas|ido|ida|idos|idas|se)?)\b",
    re.IGNORECASE,
)
_SERIAL_ACTION_RE = re.compile(
    rf"(?:,\s*|\b(?:and|or|y|e|o|u)\s+)"
    rf"(?P<action>(?:{_ACTION_WORDS})(?:ing|ed|d|es|s|ado|ada|ados|adas|ido|ida|idos|idas|se)?)\b",
    re.IGNORECASE,
)
_RESPONSIBILITY_ACTION_RE = re.compile(
    r"\b(?P<action>(?:es|son)\s+(?:(?:el|la|los|las)\s+)?"
    r"responsables?(?:\s+primari[oa]s?)?)\b",
    re.IGNORECASE,
)


def _imperative_action_match(text: str) -> re.Match[str] | None:
    match = _IMPERATIVE_ACTION_RE.search(text)
    if match is None:
        return None
    if match.group("action").lower() == "result" and not re.match(
        r"\s+in\b",
        text[match.end() :],
        re.IGNORECASE,
    ):
        return None
    if match.group("action").lower() == "secure" and re.match(
        r"\s+zone\b.{0,160}\b(?:is|are|must|shall)\b",
        text[match.end() :],
        re.IGNORECASE,
    ):
        return None
    return match


def _active_action_match(text: str) -> re.Match[str] | None:
    for match in _ACTIVE_ACTION_RE.finditer(text):
        if match.start() > 0 and text[match.start() - 1] == "-":
            continue
        following = text[match.end() :]
        preceding = text[max(0, match.start() - 24) : match.start()]
        if re.search(
            r"\b(?:of|for|with|upon|from|by|in|on|under|over)\s+"
            r"(?:(?:the|a|an|all|any|documented|formal)\s+)?$",
            preceding,
            re.IGNORECASE,
        ):
            continue
        if match.group("action").lower() in {"result", "results"} and not re.match(
            r"\s+in\b",
            following,
            re.IGNORECASE,
        ):
            continue
        if match.group("action").lower() == "reviews" and re.match(
            r"\s*(?:$|[.,;:]|for\b|of\b|looks?\b|ensures?\b|includes?\b|are\b|were\b)",
            following,
            re.IGNORECASE,
        ):
            continue
        if re.match(
            r"^\s+(?:is|are|was|were|must|shall|may|can|should|will|"
            r"debe(?:n)?|deber[aá]n?|podr[aá]n?|ser[aá]n?)\b",
            following,
            re.IGNORECASE,
        ):
            continue
        if match.start() == 0 and match.group("action").lower() in {
            "blocks",
            "controls",
            "processes",
            "records",
        }:
            continue
        return match
    return None


def _is_relative_passive(text: str, match: re.Match[str]) -> bool:
    prefix = text[max(0, match.start() - 28) : match.start()]
    return bool(
        re.search(
            r"\b(?:that|which|who|whose|que|quien|cuyo|cuya)\s+$",
            prefix,
            re.IGNORECASE,
        )
    )


def _main_passive_matches(text: str) -> list[re.Match[str]]:
    return [
        match
        for match in _PASSIVE_ACTION_RE.finditer(text)
        if not _is_relative_passive(text, match)
    ]


def infer_modality(text: str, clause_type: str = "requirement") -> str:
    if clause_type != "requirement":
        return "not_applicable"
    prohibition = re.search(
        r"\b(?:must not|shall not|may not|must never|(?:is|are|was|were|does|do)\s+(?:not|never)|"
        r"(?:is|are)\s+(?:strictly\s+)?prohibited|"
        r"no\s+(?:se\s+)?podr[aá]n?|no (?:deber[aá]n?|debe(?:n)?))\b",
        text,
        re.IGNORECASE,
    )
    # "is not expected" commonly appears in explanatory subordinate clauses
    # and is not a prohibition on the primary regulatory predicate.
    if prohibition is not None and re.match(
        r"(?:is|are|was|were)\s+not\s+expected\b",
        text[prohibition.start() :],
        re.IGNORECASE,
    ):
        prohibition = None
    permission = re.search(
        r"\b(?:may|can|(?:is|are)\s+(?:only\s+)?(?:allowed|permitted)|"
        r"podr[aá]n?|(?:se\s+)?puede(?:n)?|se podr[aá]|"
        r"ser[aá]n?\s+(?:s[oó]lo\s+)?permitid[oa]s?)\b",
        text,
        re.IGNORECASE,
    )
    action_candidates = [
        match
        for match in (
            _imperative_action_match(text),
            _LEADING_GERUND_ACTION_RE.search(text),
            _LEADING_PARTICIPLE_ACTION_RE.search(text),
            next(iter(_main_passive_matches(text)), None),
            _active_action_match(text),
            _MODAL_RE.search(text),
        )
        if match is not None
    ]
    primary_position = min((match.start() for match in action_candidates), default=len(text))
    tolerance = 3
    if prohibition is not None and prohibition.start() <= primary_position + tolerance:
        return "prohibition"
    if permission is not None and permission.start() <= primary_position + tolerance:
        return "permission"
    return "obligation"


def _modality(text: str, clause_type: str) -> str:
    return infer_modality(text, clause_type)


def _span(match: re.Match[str]) -> TextSpan:
    return TextSpan(text=match.group(0), start=match.start(), end=match.end())


def _append_unique(target: list[TextSpan], span: TextSpan) -> None:
    if span.end <= span.start or not span.text.strip():
        return
    if any(existing.start == span.start and existing.end == span.end for existing in target):
        return
    target.append(span)


def _clean_span(text: str, start: int, end: int) -> TextSpan | None:
    raw = text[start:end]
    leading = len(raw) - len(raw.lstrip(" \t\n,;:.-"))
    value = raw.strip(" \t\n,;:.-")
    if not value:
        return None
    actual_start = start + leading
    return TextSpan(value, actual_start, actual_start + len(value))


def _leading_condition_match(text: str) -> re.Match[str] | None:
    colon_match = _LEADING_COLON_CONDITION_RE.match(text)
    comma_match = _LEADING_CONDITION_RE.match(text)
    for candidate in (colon_match, comma_match):
        if candidate is not None and re.fullmatch(
            r"para\s+(?:ello|esto)",
            candidate.group("condition").strip(" ,:;.-"),
            re.IGNORECASE,
        ):
            return None
    if colon_match is None:
        return comma_match
    if comma_match is None:
        return colon_match
    between = text[comma_match.end() : colon_match.end()]
    if (
        _MODAL_RE.search(between)
        or _PASSIVE_ACTION_RE.search(between)
        or _active_action_match(between)
    ):
        return comma_match
    return colon_match


_LEADING_CONDITION_TOKEN_RE = re.compile(
    r"^(?:only\s+if|if|when|whenever|where|unless|before|after|until|upon|"
    r"in case of|for|cuando|siempre que|si|salvo que|antes de|despu[eé]s de|"
    r"hasta|al|en caso de|para|como parte de)\b",
    re.IGNORECASE,
)


def _robust_leading_condition_spans(
    text: str,
    clause_type: str,
) -> list[TextSpan]:
    """Recover leading conditions without truncating embedded comma lists."""

    starts = [0]
    starts.extend(match.end() for match in re.finditer(r"(?<=[.!?])\s+", text))
    output: list[TextSpan] = []
    for sentence_start in starts:
        sentence = text[sentence_start:]
        reference = _REFERENCE_PREFIX_RE.match(sentence)
        prefix_length = reference.end() if reference is not None else 0
        candidate = sentence[prefix_length:]
        marker = _LEADING_CONDITION_TOKEN_RE.match(candidate)
        if marker is None or re.match(r"para\s+(?:ello|esto)\b", candidate, re.I):
            continue

        if clause_type == "testing_procedure":
            predicates = list(_VERIFICATION_METHOD_RE.finditer(candidate, marker.end()))
            predicate_positions = [match.start() for match in predicates]
        else:
            predicates = list(_MODAL_RE.finditer(candidate, marker.end()))
            predicate_positions = [match.start() for match in predicates]
            if not predicates:
                predicates = list(_PASSIVE_ACTION_RE.finditer(candidate, marker.end()))
                predicate_positions = [match.start() for match in predicates]
            if not predicates:
                active = _active_action_match(candidate[marker.end() :])
                predicate_positions = (
                    [marker.end() + active.start()] if active is not None else []
                )
        if not predicate_positions:
            continue
        predicate_start = predicate_positions[-1]
        separators = [
            match
            for match in re.finditer(r"[,;:]\s*", candidate[marker.end() : predicate_start])
        ]
        if not separators:
            continue
        condition_end = marker.end() + separators[-1].start()
        span = _clean_span(
            text,
            sentence_start + prefix_length,
            sentence_start + prefix_length + condition_end,
        )
        if span is not None:
            _append_unique(output, span)
    return output


def _sentence_bounds(text: str, position: int) -> tuple[int, int]:
    start_candidates = [text.rfind(mark, 0, position) for mark in (".", ";", "\n")]
    start = max(start_candidates) + 1
    endings = [index for mark in (".", ";", "\n") if (index := text.find(mark, position)) >= 0]
    end = min(endings) + 1 if endings else len(text)
    return start, end


def _coordinated_action_end(text: str, tokens: list[re.Match[str]], first: int = 0) -> int:
    action_end = tokens[first].end()
    cursor = first + 1
    if tokens[first].group(0).lower() in {"be", "ser", "estar"}:
        candidate_index = cursor
        while candidate_index < len(tokens) and (
            tokens[candidate_index].group(0).lower() in {
            "only",
            "also",
            "always",
            "never",
            "not",
            "solamente",
            "solo",
            "también",
            "siempre",
            "nunca",
            "no",
            }
            or tokens[candidate_index].group(0).lower().endswith("ly")
        ):
            candidate_index += 1
        if candidate_index < len(tokens):
            candidate = tokens[candidate_index].group(0).lower()
            if _looks_like_action_token(candidate) or candidate in {
                "available",
                "identifiable",
                "possible",
                "secure",
                "unique",
            }:
                action_end = tokens[candidate_index].end()
                cursor = candidate_index + 1
    while cursor + 1 < len(tokens):
        connector = tokens[cursor].group(0).lower()
        candidate = tokens[cursor + 1].group(0).lower()
        if (
            _looks_like_action_token(connector)
            and "," in text[action_end : tokens[cursor].start()]
        ):
            action_end = tokens[cursor].end()
            cursor += 1
            continue
        if connector not in {"and", "or", "y", "e", "o", "u"}:
            break
        if not re.match(rf"^(?:{_ACTION_WORDS})(?:ing|ed|d|es|s|ado|ada|idos?|idas?|se)?$", candidate, re.I):
            break
        action_end = tokens[cursor + 1].end()
        cursor += 2
    return action_end


def _looks_like_action_token(value: str) -> bool:
    lower = value.lower()
    lexical = lower[3:] if lower.startswith("re-") else lower
    if lower in {"be", "have", "ser", "estar", "shipped"}:
        return True
    if re.match(
        rf"^(?:{_ACTION_WORDS})(?:ing|ed|d|es|s|ado|ada|ados|adas|ido|ida|idos|idas|se)?$",
        lexical,
        re.IGNORECASE,
    ):
        return True
    return False


def _extract_modal_clauses(text: str, annotation: Annotation) -> None:
    for modal in _MODAL_RE.finditer(text):
        sentence_start, sentence_end = _sentence_bounds(text, modal.start())
        prefix_start = sentence_start
        prefix = text[prefix_start : modal.start()]
        reference_prefix = _REFERENCE_PREFIX_RE.match(prefix)
        if reference_prefix:
            prefix_start += reference_prefix.end()
            prefix = text[prefix_start : modal.start()]
        leading_condition = _leading_condition_match(prefix)
        if leading_condition:
            condition_start = prefix_start + leading_condition.start("condition")
            condition_end = prefix_start + leading_condition.end("condition")
            _append_unique(
                annotation.condition,
                TextSpan(text[condition_start:condition_end], condition_start, condition_end),
            )
            prefix_start += leading_condition.end()
            prefix = text[prefix_start : modal.start()]

        anchors = list(_SUBJECT_ANCHOR_RE.finditer(prefix))
        if anchors:
            relative_start = anchors[-1].start()
            subject_text = prefix[relative_start:].strip(" ,:;-")
            if len(subject_text) > 120 or re.search(r"[;:]", subject_text):
                subject_text = anchors[-1].group(0)
                relative_start = anchors[-1].start()
        else:
            subject_text = re.sub(
                r"^\s*(?:(?:Requirement\s+\d+(?:\.\d+)*|(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s*)?",
                "",
                prefix,
                flags=re.IGNORECASE,
            ).strip(" ,:;-")
            relative_start = prefix.rfind(subject_text) if subject_text else -1
        if subject_text.lower() == "se":
            subject_text = ""
        if subject_text and relative_start >= 0:
            start = prefix_start + relative_start
            _append_unique(annotation.subject, TextSpan(subject_text, start, start + len(subject_text)))

        tail_start = modal.end()
        tokens = list(_TOKEN_RE.finditer(text, tail_start, sentence_end))
        if not tokens:
            continue
        first_action_index = next(
            (
                index
                for index, token in enumerate(tokens[:16])
                if _looks_like_action_token(token.group(0))
            ),
            None,
        )
        if first_action_index is None:
            continue
        action_start = tokens[first_action_index].start()
        action_end = _coordinated_action_end(text, tokens, first_action_index)
        _append_unique(
            annotation.action,
            TextSpan(text[action_start:action_end], action_start, action_end),
        )

        condition = _CONDITION_MARK_RE.search(text, action_end, sentence_end)
        frequency = _FREQUENCY_RE.search(text, action_end, condition.start() if condition else sentence_end)
        object_start = action_end
        boundaries = [match.start() for match in (condition, frequency) if match]
        object_end = min(boundaries) if boundaries else sentence_end
        object_span = _clean_span(text, object_start, object_end)
        if object_span:
            _append_unique(annotation.object, object_span)
        if frequency:
            _append_unique(annotation.frequency, _span(frequency))
        if condition:
            condition_span = _clean_span(text, condition.start(), sentence_end)
            if condition_span:
                _append_unique(annotation.condition, condition_span)

        coordinated = []
        for match in _COORDINATED_ACTION_RE.finditer(text, action_end, sentence_end):
            between = text[action_end : match.start()]
            if re.search(
                r"\b(?:that|which|who|whose|que|quien|cuyo|para\s+que)\b",
                between,
                re.IGNORECASE,
            ):
                continue
            if re.search(r"(?:ed|d)\s*$", match.group("action"), re.IGNORECASE) and re.search(
                r"\b(?:without|with|using|including)\b",
                between,
                re.IGNORECASE,
            ):
                continue
            coordinated.append(match)
        for index, match in enumerate(coordinated):
            coordinated_start, coordinated_end = match.span("action")
            _append_unique(
                annotation.action,
                TextSpan(
                    text[coordinated_start:coordinated_end],
                    coordinated_start,
                    coordinated_end,
                ),
            )
            next_boundary = (
                coordinated[index + 1].start()
                if index + 1 < len(coordinated)
                else sentence_end
            )
            coordinated_object = _clean_span(text, coordinated_end, next_boundary)
            if coordinated_object:
                _append_unique(annotation.object, coordinated_object)


def _extract_non_modal_clause(
    text: str,
    annotation: Annotation,
    document_profile: str,
) -> None:
    responsibility = _RESPONSIBILITY_ACTION_RE.search(text)
    if responsibility:
        action_start, action_end = responsibility.span("action")
        subject_span = _clean_span(text, 0, action_start)
        if subject_span:
            subject_text = _REFERENCE_PREFIX_RE.sub("", subject_span.text).strip(" ,:;.-")
            if subject_text:
                subject_start = text.find(subject_text, subject_span.start, subject_span.end)
                if subject_start >= 0:
                    _append_unique(
                        annotation.subject,
                        TextSpan(subject_text, subject_start, subject_start + len(subject_text)),
                    )
        _append_unique(
            annotation.action,
            TextSpan(text[action_start:action_end], action_start, action_end),
        )
        object_span = _clean_span(text, action_end, len(text))
        if object_span:
            _append_unique(annotation.object, object_span)
        return

    colon_infinitive = (
        _COLON_INFINITIVE_ACTION_RE.search(text)
        if document_profile in {"bcra_a7724", "generic"}
        else None
    )
    if colon_infinitive:
        action_start, action_end = colon_infinitive.span("action")
        _append_unique(
            annotation.action,
            TextSpan(text[action_start:action_end], action_start, action_end),
        )
        condition = _CONDITION_MARK_RE.search(text, action_end)
        frequency = _FREQUENCY_RE.search(
            text,
            action_end,
            condition.start() if condition else len(text),
        )
        boundaries = [match.start() for match in (condition, frequency) if match]
        object_span = _clean_span(
            text,
            action_end,
            min(boundaries) if boundaries else len(text),
        )
        if object_span:
            _append_unique(annotation.object, object_span)
        if condition:
            condition_span = _clean_span(text, condition.start(), len(text))
            if condition_span:
                _append_unique(annotation.condition, condition_span)
        if frequency:
            _append_unique(annotation.frequency, _span(frequency))
        return

    colon_passive = _COLON_PASSIVE_ACTION_RE.search(text)
    if colon_passive:
        action_start, action_end = colon_passive.span("action")
        action_span = _clean_span(text, action_start, action_end)
        if action_span:
            _append_unique(annotation.action, action_span)
        subject_span = _clean_span(text, 0, colon_passive.start())
        if subject_span:
            subject_text = _REFERENCE_PREFIX_RE.sub("", subject_span.text).strip(" ,:;.-")
            if subject_text:
                start = text.find(subject_text, subject_span.start, subject_span.end)
                _append_unique(
                    annotation.subject,
                    TextSpan(subject_text, start, start + len(subject_text)),
                )
        condition = _CONDITION_MARK_RE.search(text, action_end)
        frequency = _FREQUENCY_RE.search(
            text,
            action_end,
            condition.start() if condition else len(text),
        )
        boundaries = [match.start() for match in (condition, frequency) if match]
        object_span = _clean_span(
            text,
            action_end,
            min(boundaries) if boundaries else len(text),
        )
        if object_span:
            _append_unique(annotation.object, object_span)
        if condition:
            condition_span = _clean_span(text, condition.start(), len(text))
            if condition_span:
                _append_unique(annotation.condition, condition_span)
        if frequency:
            _append_unique(annotation.frequency, _span(frequency))
        return

    imperative = (
        _imperative_action_match(text)
        or _LEADING_GERUND_ACTION_RE.search(text)
        or _LEADING_PARTICIPLE_ACTION_RE.search(text)
    )
    if imperative:
        action_start, action_end = imperative.span("action")
        # Keep slash-coordinated imperatives (for example SWIFT's literal
        # "Control/Protect") intact. Tokenization deliberately ignores '/'.
        if "/" not in imperative.group("action"):
            tokens = list(_TOKEN_RE.finditer(text, action_start))
            action_end = _coordinated_action_end(text, tokens)
        _append_unique(
            annotation.action,
            TextSpan(text[action_start:action_end], action_start, action_end),
        )
        condition = _CONDITION_MARK_RE.search(text, action_end)
        frequency = _FREQUENCY_RE.search(text, action_end, condition.start() if condition else len(text))
        boundaries = [match.start() for match in (condition, frequency) if match]
        object_end = min(boundaries) if boundaries else len(text)
        object_span = _clean_span(text, action_end, object_end)
        if object_span:
            _append_unique(annotation.object, object_span)
        if condition:
            condition_span = _clean_span(text, condition.start(), len(text))
            if condition_span:
                _append_unique(annotation.condition, condition_span)
        if frequency:
            _append_unique(annotation.frequency, _span(frequency))
        for serial in _SERIAL_ACTION_RE.finditer(text, action_end):
            between = text[action_end : serial.start()]
            if re.search(
                r"\b(?:that|which|who|whose|que|quien|cuyo|para\s+que)\b",
                between,
                re.IGNORECASE,
            ):
                continue
            serial_start, serial_end = serial.span("action")
            serial_action = text[serial_start:serial_end]
            following = text[serial_end:]
            if serial_action.lower() in {"result", "results"} and not re.match(
                r"\s+in\b",
                following,
                re.IGNORECASE,
            ):
                continue
            if re.search(r"ed$", serial_action, re.IGNORECASE) and re.match(
                r"\s+by\b",
                following,
                re.IGNORECASE,
            ):
                continue
            _append_unique(
                annotation.action,
                TextSpan(text[serial_start:serial_end], serial_start, serial_end),
            )
        return

    raw_passives = _main_passive_matches(text)
    passives: list[re.Match[str]] = []
    for passive_candidate in raw_passives:
        if passives:
            previous = passives[-1]
            previous_sentence_start, previous_sentence_end = _sentence_bounds(
                text,
                previous.start(),
            )
            if passive_candidate.start() < previous_sentence_end:
                intervening_condition = _CONDITION_MARK_RE.search(
                    text,
                    previous.end("action"),
                    passive_candidate.start(),
                )
                if intervening_condition and ":" not in text[
                    previous.end("action") : passive_candidate.start()
                ]:
                    continue
        passives.append(passive_candidate)
    if passives:
        previous_action_end = 0
        for index, passive in enumerate(passives):
            action_start, action_end = passive.span("action")
            _append_unique(
                annotation.action,
                TextSpan(text[action_start:action_end], action_start, action_end),
            )

            object_span = _clean_span(
                text,
                0 if index == 0 else previous_action_end,
                passive.start(),
            )
            previous_action_end = action_end
            if not object_span:
                continue

            object_text = object_span.text
            if index == 0:
                object_text = _REFERENCE_PREFIX_RE.sub("", object_text).strip(" ,:;.-")
            else:
                # Between coordinated passive predicates, retain the noun phrase
                # immediately preceding the next verb (for example,
                # "... and these applications are protected").
                conjunctions = list(re.finditer(r"\b(?:and|y|e)\s+", object_text, re.I))
                if conjunctions:
                    object_text = object_text[conjunctions[-1].end() :].strip(" ,:;.-")
                elif ":" in object_text:
                    object_text = object_text.rsplit(":", 1)[-1].strip(" ,:;.-")

            if not object_text:
                continue
            object_start = text.find(object_text, object_span.start, object_span.end)
            if object_start < 0:
                continue

            if index == 0:
                leading_condition = _leading_condition_match(object_text)
                if leading_condition:
                    condition_start = object_start + leading_condition.start("condition")
                    condition_end = object_start + leading_condition.end("condition")
                    _append_unique(
                        annotation.condition,
                        TextSpan(
                            text[condition_start:condition_end],
                            condition_start,
                            condition_end,
                        ),
                    )
                    object_text = object_text[leading_condition.end() :].strip(" ,:;.-")
                    object_start = text.find(
                        object_text,
                        condition_end,
                        object_span.end,
                    )

            if object_text and ":" in object_text:
                object_text = object_text.rsplit(":", 1)[-1].strip(" ,:;.-")
                object_start = text.find(
                    object_text,
                    object_span.start,
                    object_span.end,
                )

            if object_text and object_start >= 0:
                _append_unique(
                    annotation.object,
                    TextSpan(object_text, object_start, object_start + len(object_text)),
                )

            _, sentence_end = _sentence_bounds(text, passive.start())
            trailing_condition = _CONDITION_MARK_RE.search(text, action_end, sentence_end)
            if trailing_condition:
                condition_end = sentence_end
                condition_span = _clean_span(
                    text,
                    trailing_condition.start(),
                    condition_end,
                )
                if condition_span:
                    _append_unique(annotation.condition, condition_span)

        detail_action = _COLON_DETAIL_ACTION_RE.search(text)
        if detail_action:
            detail_start, detail_end = detail_action.span("action")
            _append_unique(
                annotation.action,
                TextSpan(text[detail_start:detail_end], detail_start, detail_end),
            )
            detail_object = _clean_span(text, detail_end, len(text))
            if detail_object:
                _append_unique(annotation.object, detail_object)
        return

    active = _active_action_match(text)
    if active:
        action_start, action_end = active.span("action")
        tokens = list(_TOKEN_RE.finditer(text, action_start))
        action_end = _coordinated_action_end(text, tokens)
        subject_span = _clean_span(text, 0, action_start)
        if subject_span:
            subject_text = _REFERENCE_PREFIX_RE.sub("", subject_span.text).strip(" ,:;.-")
            subject_text = re.sub(
                r"\s+(?:does|do)\s+not\s*$",
                "",
                subject_text,
                flags=re.IGNORECASE,
            ).strip(" ,:;.-")
            if subject_text:
                subject_start = text.find(subject_text, subject_span.start, subject_span.end)
                if subject_start >= 0:
                    _append_unique(
                        annotation.subject,
                        TextSpan(subject_text, subject_start, subject_start + len(subject_text)),
                    )
        _append_unique(
            annotation.action,
            TextSpan(text[action_start:action_end], action_start, action_end),
        )
        object_span = _clean_span(text, action_end, len(text))
        if object_span:
            _append_unique(annotation.object, object_span)


def _iter_phrase_spans(pattern: re.Pattern[str], text: str) -> Iterable[TextSpan]:
    for match in pattern.finditer(text):
        span = _clean_span(text, match.start(), match.end())
        if span:
            yield span


def _requirement_evidence_spans(text: str) -> Iterable[TextSpan]:
    for pattern in _REQUIREMENT_EVIDENCE_PATTERNS:
        for match in pattern.finditer(text):
            span = _clean_span(text, match.start(), match.end())
            if span is not None:
                yield span


def _extract_testing_evidence(text: str, annotation: Annotation) -> None:
    methods = list(_VERIFICATION_METHOD_RE.finditer(text))
    for match in methods:
        _append_unique(annotation.verification_method, _span(match))
        if match.group(0).lower() in _NON_DOCUMENTARY_METHODS:
            continue
        boundary_match = re.search(
            r"\b(?:to\s+verify|and\s+(?:examine|interview|observe|inspect|obtain|verify|check|"
            r"compare|review|test)|para\s+verificar|y\s+(?:examinar|entrevistar|observar|"
            r"inspeccionar|obtener|verificar|comparar|revisar))\b|[.;]",
            text[match.end() :],
            re.IGNORECASE,
        )
        end = match.end() + boundary_match.start() if boundary_match else len(text)
        candidate = _clean_span(text, match.end(), end)
        if (
            candidate
            and 2 <= len(candidate.text.split()) <= 24
            and not re.match(r"^(?:that|whether|if|que|si)\b", candidate.text, re.IGNORECASE)
        ):
            _append_unique(annotation.evidence_required, candidate)


def _keep_maximal_spans(spans: list[TextSpan], minimum_words: int = 1) -> list[TextSpan]:
    candidates = [span for span in spans if len(span.text.split()) >= minimum_words]
    selected: list[TextSpan] = []
    for candidate in sorted(candidates, key=lambda value: (-(value.end - value.start), value.start)):
        if any(
            existing.start <= candidate.start and existing.end >= candidate.end
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda value: (value.start, value.end))


_DANGLING_CONNECTOR_RE = re.compile(
    r"(?:\s+\b(?:and|or|of|for|to|with|de|del|para|con|y|o)\b)+\s*$",
    re.IGNORECASE,
)


def _trim_dangling_connectors(spans: list[TextSpan]) -> list[TextSpan]:
    output: list[TextSpan] = []
    for span in spans:
        match = _DANGLING_CONNECTOR_RE.search(span.text)
        end = span.end if match is None else span.start + match.start()
        value = span.text[: end - span.start].rstrip(" ,;:-")
        if not value or re.fullmatch(r"(?:administrator\s+)?log\s+on", value, re.IGNORECASE):
            continue
        _append_unique(output, TextSpan(value, span.start, span.start + len(value)))
    return output


_CONTROL_DETERMINER_RE = re.compile(
    r"^(?:the|a|an|all|any|this|these|those|documented|formal|"
    r"el|la|los|las|un|una|unos|unas|todo|toda|todos|todas|documentad[oa]s?|formal)\s+",
    re.IGNORECASE,
)
_DISTINCTIVE_CONTROL_RE = re.compile(
    r"^(?:MFA|2FA|firewalls?|cortafuegos|encryption|cifrado|segmentation|segmentaci[oó]n|"
    r"anti-malware|HSMs?)$",
    re.IGNORECASE,
)
_BARE_GENERIC_CONTROL_RE = re.compile(
    r"^(?:controls?|systems?|processes?|procedures?|policies|policy|frameworks?|mechanisms?|"
    r"measures?|plans?|monitoring|controles?|sistemas?|procesos?|procedimientos?|pol[ií]ticas?|"
    r"marcos?|mecanismos?|medidas?|planes?|monitoreo)$",
    re.IGNORECASE,
)


def _refine_control_spans(spans: list[TextSpan]) -> list[TextSpan]:
    refined: list[TextSpan] = []
    for span in spans:
        value = span.text.strip()
        canonical_head = re.match(
            r"^(?:(?:the|a|an|el|la|un|una)\s+)?(?P<head>"
            r"anti-malware\s+software|endpoint\s+protection\s+platform(?:\s*\(EPP\))?|"
            r"endpoint\s+detection\s+and\s+response(?:\s*\(EDR\))?|incident\s+response"
            r")(?=\W|$)",
            value,
            re.IGNORECASE,
        )
        if canonical_head is not None:
            head = canonical_head.group("head")
            relative = span.text.lower().find(head.lower())
            span = TextSpan(
                span.text[relative : relative + len(head)],
                span.start + relative,
                span.start + relative + len(head),
            )
            value = span.text
        exact_head = re.match(
            r"^(?:un\s+)?esquema\s+de\s+control\s+y\s+monitoreo\s+continuo\b",
            value,
            re.IGNORECASE,
        )
        if exact_head is not None and exact_head.end() < len(value):
            trimmed = value[: exact_head.end()]
            relative = span.text.find(trimmed)
            span = TextSpan(
                trimmed,
                span.start + relative,
                span.start + relative + len(trimmed),
            )
            value = trimmed
        prefix = _CONTROL_DETERMINER_RE.match(value)
        if prefix:
            remainder = value[prefix.end() :].strip()
            if _BARE_GENERIC_CONTROL_RE.fullmatch(remainder):
                continue
            if _DISTINCTIVE_CONTROL_RE.fullmatch(remainder):
                relative = span.text.find(remainder)
                span = TextSpan(
                    remainder,
                    span.start + relative,
                    span.start + relative + len(remainder),
                )
                value = remainder
        if _BARE_GENERIC_CONTROL_RE.fullmatch(value):
            continue
        _append_unique(refined, span)
    return _keep_maximal_spans(refined)


def extract_annotation(
    text: str,
    clause_type: str,
    modality: str | None = None,
    *,
    document_profile: str = "generic",
    context_role: str | None = None,
) -> Annotation:
    """Create high-precision literal bootstrap spans for supervised training."""

    modality = modality or _modality(text, clause_type)
    annotation = Annotation(clause_type=clause_type, modality=modality)

    if clause_type in {"requirement", "testing_procedure"}:
        for span in _robust_leading_condition_spans(text, clause_type):
            _append_unique(annotation.condition, span)

    if clause_type == "requirement":
        predicate_floor = 0
        reference_prefix = _REFERENCE_PREFIX_RE.match(text)
        if reference_prefix:
            predicate_floor = reference_prefix.end()
        leading_condition = _leading_condition_match(text[predicate_floor:])
        if leading_condition:
            predicate_floor += leading_condition.end()
        predicate_candidates = [
            match
            for match in (
                _imperative_action_match(text),
                _LEADING_GERUND_ACTION_RE.search(text),
                _LEADING_PARTICIPLE_ACTION_RE.search(text),
            next(iter(_main_passive_matches(text)), None),
                _active_action_match(text),
            )
            if match is not None and match.start() >= predicate_floor
        ]
        leading_predicate = min(
            predicate_candidates,
            key=lambda match: match.start(),
            default=None,
        )
        modal = next(
            (
                match
                for match in _MODAL_RE.finditer(text)
                if match.start() >= predicate_floor
            ),
            None,
        )
        if leading_predicate is not None and (
            modal is None or leading_predicate.start() <= modal.start()
        ):
            _extract_non_modal_clause(text, annotation, document_profile)
        elif modal is not None:
            _extract_modal_clauses(text, annotation)
        else:
            _extract_non_modal_clause(text, annotation, document_profile)

    if clause_type == "requirement":
        for match in _FREQUENCY_RE.finditer(text):
            _append_unique(annotation.frequency, _span(match))

    if clause_type == "requirement":
        for span in _iter_phrase_spans(_CONTROL_PHRASE_RE, text):
            if len(span.text.split()) >= 2 or re.search(
                r"(?:MFA|2FA|HSMs?|firewall|cortafuegos|encryption|cifrado|segmentation|segmentaci[oó]n)",
                span.text,
                re.IGNORECASE,
            ):
                _append_unique(annotation.control_expected, span)
        for span in _requirement_evidence_spans(text):
            if len(span.text.split()) >= 2:
                _append_unique(annotation.evidence_required, span)

    if clause_type == "testing_procedure":
        for span in _iter_phrase_spans(_EVIDENCE_PHRASE_RE, text):
            if len(span.text.split()) >= 2:
                _append_unique(annotation.evidence_required, span)
        _extract_testing_evidence(text, annotation)

    annotation.control_expected = _refine_control_spans(
        [
            span
            for span in annotation.control_expected
            if len(span.text.split()) >= 2
            or re.search(
                r"\b(?:MFA|2FA|HSMs?|firewalls?|cortafuegos|encryption|cifrado|segmentation|segmentaci[oó]n)\b",
                span.text,
                re.IGNORECASE,
            )
        ]
    )
    annotation.condition = _keep_maximal_spans(annotation.condition)
    annotation.evidence_required = _keep_maximal_spans(
        _trim_dangling_connectors(annotation.evidence_required),
        2,
    )
    annotation.verification_method = _keep_maximal_spans(annotation.verification_method)

    annotation.validate(text)
    return annotation


_CLAUSE_BOUNDARY_RE = re.compile(
    r"\n+|(?<=[.!?])\s+(?=(?:[A-ZÁÉÍÓÚÑ]|(?:Requirement|Control Objective)\s+\d|"
    r"\d+(?:[.-]\d+)))"
)
_EXPLANATORY_CLAUSE_RE = re.compile(
    r"^(?:Notes?|For example|As an example|See|Refer to|I\.e\.|E\.g\.)"
    r"(?=\s|[:;,])\s*[:;,]?",
    re.IGNORECASE,
)


def _extract_annotation_by_clause_base(
    text: str,
    clause_type: str,
    modality: str | None = None,
    *,
    document_profile: str = "generic",
    context_role: str | None = None,
) -> Annotation:
    """Extract literal spans independently from every sentence or list line."""

    base = extract_annotation(
        text,
        clause_type,
        modality,
        document_profile=document_profile,
        context_role=context_role,
    )
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(text))
    if not boundaries:
        return base

    ranges: list[tuple[int, int]] = []
    cursor = 0
    for boundary in boundaries:
        ranges.append((cursor, boundary.start()))
        cursor = boundary.end()
    ranges.append((cursor, len(text)))

    combined = Annotation(clause_type=clause_type, modality=base.modality)
    seen: dict[str, set[tuple[int, int]]] = {field: set() for field in SPAN_FIELDS}
    for raw_start, raw_end in ranges:
        raw = text[raw_start:raw_end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        start = raw_start + leading
        end = raw_start + trailing
        if end - start < 4:
            continue
        part = text[start:end]
        without_reference = _REFERENCE_PREFIX_RE.sub("", part).lstrip()
        if _EXPLANATORY_CLAUSE_RE.match(without_reference):
            continue
        local = extract_annotation(
            part,
            clause_type,
            modality,
            document_profile=document_profile,
            context_role=context_role,
        )
        for field_name in SPAN_FIELDS:
            target = getattr(combined, field_name)
            for span in getattr(local, field_name):
                adjusted = TextSpan(
                    text=text[start + span.start : start + span.end],
                    start=start + span.start,
                    end=start + span.end,
                )
                key = (adjusted.start, adjusted.end)
                if key not in seen[field_name]:
                    target.append(adjusted)
                    seen[field_name].add(key)
    combined.validate(text)
    return combined


def suggest_annotation(
    text: str,
    *,
    context_role: str | None = None,
    column_band: str | None = None,
    reference: str | None = None,
    filename: str = "",
    document_profile: str | None = None,
) -> tuple[Annotation, dict[str, float | str]]:
    profile = document_profile or detect_document_profile(filename)
    clause_type, modality, confidence = weak_clause_type(
        text,
        context_role=context_role,
        column_band=column_band,
        reference=reference,
        filename=filename,
        document_profile=profile,
    )
    annotation = extract_annotation_by_clause(
        text,
        clause_type,
        modality,
        document_profile=profile,
        context_role=context_role,
    )
    metadata: dict[str, float | str] = {
        "method": "profile_aware_weak_supervision_v5",
        "clause_confidence": confidence,
        "context_role": context_role or "none",
        "column_band": column_band or "unknown",
        "document_profile": profile,
    }
    return annotation, metadata


def extract_annotation_by_clause(
    text: str,
    clause_type: str,
    modality: str | None = None,
    *,
    document_profile: str = "generic",
    context_role: str | None = None,
) -> Annotation:
    """Extract literal spans per sentence and apply the v0.8 refinement layer."""

    from .refinement import refine_annotation

    base = _extract_annotation_by_clause_base(
        text,
        clause_type,
        modality,
        document_profile=document_profile,
        context_role=context_role,
    )
    return refine_annotation(text, base)
