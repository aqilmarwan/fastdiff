"use server";

import { signIn, signOut } from "@/lib/auth";

export async function signInAction() {
  await signIn("github", { redirectTo: "/console" });
}

export async function signOutAction() {
  await signOut({ redirectTo: "/" });
}
