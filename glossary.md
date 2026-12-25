---
title: Glossary
dek: The words of the trade, in plain sentences. Dotted words anywhere in the guide open the same definitions.
wide: true
bodyclass: no-terms
---
<dl class="gl">
{% assign gs = site.data.glossary | sort: "t" %}{% for g in gs %}<dt id="g-{{ g.t | slugify }}">{{ g.t }}{% if g.a %}<small>{{ g.a | join: ", " }}</small>{% endif %}</dt><dd>{{ g.d }}{% if g.u %} <a href="{{ g.u | relative_url }}">Read more</a>{% endif %}</dd>
{% endfor %}</dl>
