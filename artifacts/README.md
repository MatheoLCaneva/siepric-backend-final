# Artefactos del modelo

El modelo `siepric_nlp.joblib` se conserva de forma local para poder ejecutar
el backend, pero está excluido de Git. En AWS se publicará en un bucket privado
y las funciones que lo necesiten lo obtendrán mediante un rol IAM.

Versión esperada: `v0.7.0`.

Para comprobar que el archivo local no cambió:

```bash
shasum -a 256 siepric_nlp.joblib
```

El resultado esperado está guardado en `MODEL.sha256`.
