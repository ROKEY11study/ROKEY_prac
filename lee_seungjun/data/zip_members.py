"""Read members by verified archive index and raw filename without extracting ZIPs."""
from collections import OrderedDict
import os
from pathlib import Path
from zipfile import ZipFile


def open_archive(path):
    """Open the ZIP in the same filename encoding used by the verified manifests."""
    return ZipFile(path, metadata_encoding="cp866")


class ZipMembers:
    def __init__(self,root,capacity=12):
        if capacity<1:
            raise ValueError("capacity must be positive")
        self.root=Path(root)
        self.capacity=capacity
        self.pid=None
        self.handles=OrderedDict()

    def close(self):
        for archive,_ in self.handles.values():
            archive.close()
        self.handles.clear()

    def __getstate__(self):
        return dict(root=self.root,capacity=self.capacity,pid=None,handles=OrderedDict())

    def read(self,path,index,member):
        if os.getpid()!=self.pid:
            self.close()
            self.pid=os.getpid()
        if path not in self.handles:
            archive=open_archive(self.root/path)
            self.handles[path]=(archive,archive.infolist())
            if len(self.handles)>self.capacity:
                _,(expired,_)=self.handles.popitem(last=False)
                expired.close()
        self.handles.move_to_end(path)
        archive,entries=self.handles[path]
        entry=entries[int(index)]
        if entry.filename!=member:
            raise ValueError(f"ZIP index differs from manifest: {path}")
        return archive.read(entry)
