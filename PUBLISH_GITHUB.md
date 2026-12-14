# Как выложить прототип в Git / GitHub

Методичка (п. 5.1): код хранится в системе контроля версий Git; публичный репозиторий
(по согласованию с руководителем) даёт дополнительно 1–5 баллов (вариативная часть).

1. Установите Git и войдите в GitHub (github.com → New repository → имя, например `nir-dmpipeline`,
   Public, без README).
2. В папке `prototype` выполните:

```bash
git init
git add .
git commit -m "Прототип dmpipeline: НИР, 3 семестр"
git branch -M main
git remote add origin https://github.com/<ваш-логин>/nir-dmpipeline.git
git push -u origin main
```

3. Ссылку на репозиторий впишите в отчёт (раздел 3.1, вместо «[ссылка на репозиторий]»)
   и в README.
