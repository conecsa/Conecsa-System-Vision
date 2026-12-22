// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! Which replies to repeated status reads still count.

/// Orders the reads of one status and the events that report it. A view reads
/// from timers, from events and after actions, so replies may arrive out of
/// order; one asked for before the state already shown describes an older one.
#[derive(Clone, Copy, Default)]
pub(crate) struct ReplyOrder {
    asked: u32,
    shown: u32,
}

impl ReplyOrder {
    /// Number a request about to be sent.
    pub(crate) fn ask(&mut self) -> u32 {
        self.asked += 1;
        self.asked
    }

    /// Whether the reply to `request` is news; it is then the one shown. Not
    /// "is it the latest request": on a link slower than the timer none
    /// ever would be.
    pub(crate) fn accept(&mut self, request: u32) -> bool {
        let news = request > self.shown;
        if news {
            self.shown = request;
        }
        news
    }

    /// An event brought the state itself and it is shown: every read still
    /// under way was asked for before it.
    pub(crate) fn pushed(&mut self) {
        self.shown = self.ask();
    }
}

#[cfg(test)]
mod tests;
