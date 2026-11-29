from collections import deque

from ..constants import FILE_READ, PYTHON, SHELL


class DependencyGraph:
    def expand(self, seeds, pool, documents, allowed, max_depth=2):
        selected = set(seeds) & allowed
        queue = deque((rid, 0) for rid in sorted(selected))
        while queue:
            rid, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            doc = documents.get(rid)
            tool = pool.tools_by_resource_id.get(rid)
            names = list(doc.enrichment.depends_on) if doc else []
            if rid in pool.skills_by_resource_id:
                names.extend((FILE_READ, SHELL, PYTHON))
            if (
                rid.startswith("mcp:")
                or tool
                and (tool.name == SHELL or tool.name.startswith("web_search_"))
            ):
                names.append(FILE_READ)
            for name in names:
                resolved = pool.tool_name_to_resource_id.get(name, name)
                if resolved in allowed and resolved not in selected:
                    selected.add(resolved)
                    queue.append((resolved, depth + 1))
        return selected
