"""Treeview columns sized to their headers and actual cell text."""

from tkinter import font as tkfont, ttk


class AdaptiveTree(ttk.Treeview):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._font = tkfont.nametofont("TkDefaultFont", root=self)
        self._widths = {}
        self._pending_fit = None
        self.reset_widths()

    def reset_widths(self):
        self._widths.clear()
        for iid in self.get_children():
            self._measure(self.item(iid, "values"))
        self._schedule_fit()

    def insert(self, parent, index, iid=None, **kwargs):
        item = super().insert(parent, index, iid=iid, **kwargs)
        self._measure(kwargs.get("values", ()))
        return item

    def item(self, item, option=None, **kwargs):
        result = super().item(item, option, **kwargs)
        if "values" in kwargs:
            self._measure(kwargs["values"])
        return result

    def delete(self, *items):
        super().delete(*items)
        if not self.get_children():
            self.reset_widths()

    def _measure(self, values):
        for column, value in zip(self["columns"], values):
            width = self._font.measure(str(value)) + 20
            if width > self._widths.get(column, 0):
                self._widths[column] = width
                self._schedule_fit()

    def _schedule_fit(self):
        if self._pending_fit is None:
            self._pending_fit = self.after_idle(self._fit)

    def _fit(self):
        self._pending_fit = None
        for column in self["columns"]:
            heading = self.heading(column, "text")
            minimum = max(36, self._font.measure(heading) + 24, self._widths.get(column, 0))
            self.column(column, minwidth=minimum, width=minimum)

    def destroy(self):
        if self._pending_fit is not None:
            self.after_cancel(self._pending_fit)
        super().destroy()
