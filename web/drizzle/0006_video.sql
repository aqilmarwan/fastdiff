CREATE TYPE "public"."generation_kind" AS ENUM('image', 'video');--> statement-breakpoint
CREATE TYPE "public"."moderation_subject" AS ENUM('prompt', 'upload', 'output');--> statement-breakpoint
CREATE TYPE "public"."moderation_verdict" AS ENUM('allow', 'block', 'review');--> statement-breakpoint
CREATE TYPE "public"."report_reason" AS ENUM('likeness', 'minor', 'sexual', 'violence', 'other');--> statement-breakpoint
CREATE TYPE "public"."report_status" AS ENUM('open', 'actioned', 'dismissed');--> statement-breakpoint
CREATE TYPE "public"."upload_status" AS ENUM('pending', 'approved', 'blocked');--> statement-breakpoint
CREATE TABLE "moderation_events" (
	"id" text PRIMARY KEY NOT NULL,
	"owner_id" text,
	"subject" "moderation_subject" NOT NULL,
	"verdict" "moderation_verdict" NOT NULL,
	"classifier" text NOT NULL,
	"version" text NOT NULL,
	"scores" jsonb NOT NULL,
	"reason" text,
	"generation_id" text,
	"upload_id" text,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "reports" (
	"id" text PRIMARY KEY NOT NULL,
	"generation_id" text,
	"reporter_id" text,
	"reporter_email" text,
	"reason" "report_reason" NOT NULL,
	"details" text DEFAULT '' NOT NULL,
	"status" "report_status" DEFAULT 'open' NOT NULL,
	"resolution" text,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL,
	"resolved_at" timestamp with time zone
);
--> statement-breakpoint
CREATE TABLE "uploads" (
	"id" text PRIMARY KEY NOT NULL,
	"owner_id" text NOT NULL,
	"key" text NOT NULL,
	"content_type" text NOT NULL,
	"bytes" integer NOT NULL,
	"width" integer NOT NULL,
	"height" integer NOT NULL,
	"sha256" text NOT NULL,
	"status" "upload_status" DEFAULT 'pending' NOT NULL,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "user_settings" (
	"owner_id" text PRIMARY KEY NOT NULL,
	"notify_video_email" boolean DEFAULT false NOT NULL,
	"updated_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "kind" "generation_kind" DEFAULT 'image' NOT NULL;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "media_key" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "poster_key" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "format" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "frames" integer;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "fps" integer;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "preset_id" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "upload_id" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "start_crop" jsonb;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "provider_call_id" text;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "deadline_at" timestamp with time zone;--> statement-breakpoint
ALTER TABLE "generations" ADD COLUMN "video_metrics" jsonb;--> statement-breakpoint
ALTER TABLE "moderation_events" ADD CONSTRAINT "moderation_events_owner_id_user_id_fk" FOREIGN KEY ("owner_id") REFERENCES "public"."user"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "moderation_events" ADD CONSTRAINT "moderation_events_generation_id_generations_id_fk" FOREIGN KEY ("generation_id") REFERENCES "public"."generations"("id") ON DELETE set null ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "moderation_events" ADD CONSTRAINT "moderation_events_upload_id_uploads_id_fk" FOREIGN KEY ("upload_id") REFERENCES "public"."uploads"("id") ON DELETE set null ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "reports" ADD CONSTRAINT "reports_generation_id_generations_id_fk" FOREIGN KEY ("generation_id") REFERENCES "public"."generations"("id") ON DELETE set null ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "reports" ADD CONSTRAINT "reports_reporter_id_user_id_fk" FOREIGN KEY ("reporter_id") REFERENCES "public"."user"("id") ON DELETE set null ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "uploads" ADD CONSTRAINT "uploads_owner_id_user_id_fk" FOREIGN KEY ("owner_id") REFERENCES "public"."user"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "user_settings" ADD CONSTRAINT "user_settings_owner_id_user_id_fk" FOREIGN KEY ("owner_id") REFERENCES "public"."user"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
CREATE INDEX "moderation_events_owner_created_idx" ON "moderation_events" USING btree ("owner_id","created_at");--> statement-breakpoint
CREATE INDEX "reports_status_created_idx" ON "reports" USING btree ("status","created_at");--> statement-breakpoint
CREATE INDEX "uploads_owner_created_idx" ON "uploads" USING btree ("owner_id","created_at");--> statement-breakpoint
CREATE INDEX "uploads_sha256_idx" ON "uploads" USING btree ("sha256");--> statement-breakpoint
ALTER TABLE "generations" ADD CONSTRAINT "generations_upload_id_uploads_id_fk" FOREIGN KEY ("upload_id") REFERENCES "public"."uploads"("id") ON DELETE set null ON UPDATE no action;--> statement-breakpoint
CREATE INDEX "generations_kind_created_idx" ON "generations" USING btree ("kind","created_at");