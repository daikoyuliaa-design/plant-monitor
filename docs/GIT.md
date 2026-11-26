# Як працювати з репозиторієм

Один раз:
    git clone https://github.com/ЛОГІН/plant-monitor.git
    cd plant-monitor

Щоразу перед роботою (кожен у своїй гілці):
    git switch main
    git pull
    git switch -c назва-задачі        # напр. server-ai, firmware-https, web-dashboard

Після роботи:
    git status                        # перевірте: немає паролів і зайвих файлів
    git add .
    git commit -m "Коротко: що зроблено"
    git push -u origin назва-задачі

Потім на GitHub: Compare & pull request -> Create -> Merge.

Правила: кожен працює у своїй папці (firmware / server / web).
Зміни у docs/API.md узгоджуйте всі разом.
