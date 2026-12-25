---
title: Sources & Further Reading
dek: Everything this guide was built from, and the pages that rely on each item.
wide: true
bodyclass: no-terms
---
{% assign groups = site.data.sources | group_by_exp: "x", "x[1].kind" %}
{% for g in groups %}
## {{ g.name }}

<ul class="srcs">
{% for x in g.items %}{% assign id = x[0] %}{% assign s = x[1] %}<li><a href="{{ s.url }}">{{ s.title }}</a>{% if s.by %} <span>{{ s.by }}{% if s.year %}, {{ s.year }}{% endif %}</span>{% endif %}{% if s.note %} <em>{{ s.note }}</em>{% endif %}<small>{% for p in site.data.nav %}{% for it in p.pages %}{% assign u = it.url | append: '.html' %}{% for pg in site.pages %}{% if pg.url == u and pg.src contains id %}<a href="{{ it.url | relative_url }}">{{ it.title }}</a> {% endif %}{% endfor %}{% endfor %}{% endfor %}</small></li>
{% endfor %}</ul>
{% endfor %}
